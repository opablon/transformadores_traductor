#!/usr/bin/env python3
"""
Entrenamiento del Transformador Traductor Inglés -> Español (TP3).
Aprovecha directamente la implementación base 'a' provista por la cátedra,
incorporando la medición dinámica del vocabulario con len() y el guardado periódico
de modelos y resultados sobre el conjunto independiente de validación.
"""

import argparse
import json
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path


def _asegurar_cuda_venv() -> None:
    """Incluye las bibliotecas CUDA/cuDNN de .venv en LD_LIBRARY_PATH si se ejecuta por CLI."""
    if os.environ.get("_TP3_CUDA_READY") == "1" or "ipykernel" in sys.modules:
        return
    nvidia_dirs = sorted(
        str(p) for p in Path(sys.prefix).glob("lib/python*/site-packages/nvidia/*/lib") if p.is_dir()
    )
    ld_actual = os.environ.get("LD_LIBRARY_PATH", "")
    if nvidia_dirs and any(d not in ld_actual.split(":") for d in nvidia_dirs):
        os.environ["LD_LIBRARY_PATH"] = ":".join(nvidia_dirs + ([ld_actual] if ld_actual else []))
        os.environ["_TP3_CUDA_READY"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    _asegurar_cuda_venv()

import numpy as np
import tensorflow as tf
import yaml
from tensorflow.keras.layers import TextVectorization

warnings.filterwarnings("ignore", message=".*structure of `inputs` doesn't match.*")
warnings.filterwarnings("ignore", message=".*was passed an input with a mask attached.*")

RUTA_PROYECTO = Path(__file__).resolve().parent
RUTA_IMPL_A = RUTA_PROYECTO / "a"
if str(RUTA_IMPL_A) not in sys.path:
    sys.path.insert(0, str(RUTA_IMPL_A))

# Módulos originales de la implementación 'a'
from a2 import normalize
from a5 import PositionalEmbedding
from a8 import transformer
from a9 import CustomSchedule, masked_accuracy, masked_loss


def preparar_datos(config: dict, dir_salida: Path, reiniciar: bool = False) -> dict:
    """Ejecuta la normalización Unicode NFKC, partición reproducible 70/15/15 y adaptación del vocabulario sobre entrenamiento."""
    ruta_vec = dir_salida / "vectorize.pickle"
    if not reiniciar and config.get("reanudar_entrenamiento", True) and ruta_vec.exists():
        print(f"[Datos] Reutilizando partición y vocabulario desde {ruta_vec}")
        with open(ruta_vec, "rb") as fp:
            return pickle.load(fp)

    ruta_corpus = RUTA_PROYECTO / config["ruta_corpus"]
    with open(ruta_corpus, mode="rt", encoding="utf-8") as fp:
        text_pairs = [normalize(line) for line in fp if "\t" in line]

    random.Random(int(config.get("semilla_aleatoria", 42))).shuffle(text_pairs)
    n_val = int(float(config.get("proporcion_val", 0.15)) * len(text_pairs))
    n_test = int(float(config.get("proporcion_test", 0.15)) * len(text_pairs))
    n_train = len(text_pairs) - n_val - n_test

    train_pairs = text_pairs[:n_train]
    val_pairs = text_pairs[n_train : n_train + n_val]
    test_pairs = text_pairs[n_train + n_val :]

    seq_len = int(config["seq_len"])
    max_en = int(config.get("max_vocab_en") or 0) or None
    max_es = int(config.get("max_vocab_es") or 0) or None

    eng_vectorizer = TextVectorization(
        max_tokens=max_en, standardize=None, split="whitespace",
        output_mode="int", output_sequence_length=seq_len,
    )
    fra_vectorizer = TextVectorization(
        max_tokens=max_es, standardize=None, split="whitespace",
        output_mode="int", output_sequence_length=seq_len + 1,
    )
    eng_vectorizer.adapt([p[0] for p in train_pairs])
    fra_vectorizer.adapt([p[1] for p in train_pairs])

    data = {
        "train": train_pairs, "val": val_pairs, "test": test_pairs,
        "fra_v": fra_vectorizer, "eng_v": eng_vectorizer,
    }
    with open(ruta_vec, "wb") as fp:
        pickle.dump(data, fp)
    return data


def crear_datasets(train_pairs, val_pairs, eng_vectorizer, fra_vectorizer, batch_size: int):
    """Construye los lotes vectorizados con desplazamiento causal de un token en el decodificador (teacher forcing)."""
    def format_dataset(eng, fra):
        eng = eng_vectorizer(eng)
        fra = fra_vectorizer(fra)
        return ({"encoder_inputs": eng, "decoder_inputs": fra[:, :-1]}, fra[:, 1:])

    def make_dataset(pairs):
        eng_texts, fra_texts = zip(*pairs)
        ds = tf.data.Dataset.from_tensor_slices((list(eng_texts), list(fra_texts)))
        return ds.shuffle(2048).batch(batch_size).map(format_dataset).prefetch(16).cache()

    return make_dataset(train_pairs), make_dataset(val_pairs)


def traducir(sentence: str, model, eng_vectorizer, fra_vectorizer, lookup: list[str], seq_len: int) -> str:
    """Decodificación autorregresiva codiciosa (greedy) paso a paso hasta emitir '[end]' o alcanzar seq_len."""
    enc_tokens = eng_vectorizer([sentence])
    output_sentence = ["[start]"]
    for i in range(seq_len):
        vector = fra_vectorizer([" ".join(output_sentence)])
        dec_tokens = vector[:, :-1]
        pred = model([enc_tokens, dec_tokens], training=False)
        word = lookup[int(np.argmax(pred[0, i, :]))]
        output_sentence.append(word)
        if word == "[end]":
            break
    return " ".join(output_sentence)


class SeguimientoValidacionCallback(tf.keras.callbacks.Callback):
    """Guarda historial por época, mejor modelo según pérdida de validación y traducciones de seguimiento periódicas."""

    def __init__(self, dir_salida: Path, epocas_totales: int, frecuencia: int, muestras_val, eng_v, fra_v, seq_len: int, hist_prev, evol_prev):
        super().__init__()
        self.dir_salida = dir_salida
        self.epocas_totales = epocas_totales
        self.frecuencia = max(1, frecuencia)
        self.muestras_val = muestras_val
        self.eng_v = eng_v
        self.fra_v = fra_v
        self.lookup = list(fra_v.get_vocabulary())
        self.seq_len = seq_len
        self.historial = list(hist_prev)
        self.evolucion = list(evol_prev)
        self.mejor_val_loss = min((h["val_loss"] for h in self.historial), default=float("inf"))
        self.t0 = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ep = epoch + 1
        reg = {
            "epoca": ep,
            "loss": float(logs.get("loss", 0.0)),
            "masked_accuracy": float(logs.get("masked_accuracy", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "val_masked_accuracy": float(logs.get("val_masked_accuracy", 0.0)),
            "segundos_epoca": round(time.time() - self.t0, 2),
        }
        self.historial = [h for h in self.historial if h["epoca"] != ep] + [reg]
        self.historial.sort(key=lambda x: x["epoca"])
        with open(self.dir_salida / "historial_entrenamiento.json", "w", encoding="utf-8") as fp:
            json.dump(self.historial, fp, indent=2, ensure_ascii=False)

        self.model.save(self.dir_salida / "ultimo_modelo.keras")
        if reg["val_loss"] <= self.mejor_val_loss:
            self.mejor_val_loss = reg["val_loss"]
            self.model.save(self.dir_salida / "mejor_modelo.keras")

        if ep == 1 or (ep % self.frecuencia == 0) or ep == self.epocas_totales:
            nombre_ckpt = f"traductor_epoca_{ep:03d}.keras"
            self.model.save(self.dir_salida / nombre_ckpt)
            limpiar = lambda s: " ".join(w for w in s.split() if w not in ("[start]", "[end]"))
            traducciones = []
            for ing, esp_ref in self.muestras_val:
                pred_raw = traducir(ing, self.model, self.eng_v, self.fra_v, self.lookup, self.seq_len)
                traducciones.append({
                    "ingles": ing,
                    "referencia_espanol": limpiar(esp_ref),
                    "prediccion_espanol": limpiar(pred_raw),
                    "prediccion_raw": pred_raw,
                })
            item = {**reg, "archivo_checkpoint": nombre_ckpt, "traducciones_validacion": traducciones}
            item.pop("segundos_epoca", None)
            self.evolucion = [e for e in self.evolucion if e["epoca"] != ep] + [item]
            self.evolucion.sort(key=lambda x: x["epoca"])
            with open(self.dir_salida / "evolucion_validacion.json", "w", encoding="utf-8") as fp:
                json.dump(self.evolucion, fp, indent=2, ensure_ascii=False)


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento del Transformador Traductor (Implementación 'a')")
    parser.add_argument("--config", type=str, default="configuracion.yaml", help="Ruta al archivo YAML")
    parser.add_argument("--corpus", type=str, default=None, help="Sobrescribir ruta_corpus")
    parser.add_argument("--epocas", type=int, default=None, help="Sobrescribir cantidad total de épocas")
    parser.add_argument("--dropout", type=float, default=None, help="Sobrescribir tasa de dropout")
    parser.add_argument("--frecuencia_checkpoint", type=int, default=None, help="Frecuencia de checkpoints")
    parser.add_argument("--directorio_salida", type=str, default=None, help="Directorio de salida")
    parser.add_argument("--reiniciar", action="store_true", help="Iniciar entrenamiento desde la época 1")
    return parser.parse_args()


def main() -> None:
    args = parsear_argumentos()
    with open(RUTA_PROYECTO / args.config, "r", encoding="utf-8") as fp:
        config = yaml.safe_load(fp)

    for clave_arg, clave_cfg in [
        ("corpus", "ruta_corpus"), ("epocas", "epocas"), ("dropout", "dropout"),
        ("frecuencia_checkpoint", "frecuencia_checkpoint"), ("directorio_salida", "directorio_salida"),
    ]:
        val = getattr(args, clave_arg)
        if val is not None:
            config[clave_cfg] = val

    dir_salida = RUTA_PROYECTO / config["directorio_salida"]
    dir_salida.mkdir(parents=True, exist_ok=True)

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    data = preparar_datos(config, dir_salida, reiniciar=args.reiniciar)
    train_pairs, val_pairs = data["train"], data["val"]
    eng_vectorizer, fra_vectorizer = data["eng_v"], data["fra_v"]

    # Tamaño dinámico del vocabulario usando len() como solicitó la cátedra
    vocab_size_en = len(eng_vectorizer.get_vocabulary())
    vocab_size_fr = len(fra_vectorizer.get_vocabulary())
    print(f"[Datos] Train: {len(train_pairs):,} | Val: {len(val_pairs):,} | Test: {len(data['test']):,}")
    print(f"[Vocabulario] vocab_size_en = {vocab_size_en:,} | vocab_size_fr = {vocab_size_fr:,}")

    train_ds, val_ds = crear_datasets(
        train_pairs, val_pairs, eng_vectorizer, fra_vectorizer, int(config["batch_size"])
    )

    seq_len = int(config["seq_len"])
    key_dim = int(config["key_dim"])
    epocas_totales = int(config["epocas"])
    custom_objects = {
        "PositionalEmbedding": PositionalEmbedding,
        "CustomSchedule": CustomSchedule,
        "masked_loss": masked_loss,
        "masked_accuracy": masked_accuracy,
    }

    ruta_ultimo = dir_salida / "ultimo_modelo.keras"
    ruta_hist = dir_salida / "historial_entrenamiento.json"
    ruta_evol = dir_salida / "evolucion_validacion.json"
    epoca_inicial, hist_prev, evol_prev = 0, [], []

    if not args.reiniciar and config.get("reanudar_entrenamiento", True) and ruta_ultimo.exists() and ruta_hist.exists():
        hist_prev = json.loads(ruta_hist.read_text(encoding="utf-8"))
        if ruta_evol.exists():
            evol_prev = json.loads(ruta_evol.read_text(encoding="utf-8"))
        epoca_inicial = int(hist_prev[-1]["epoca"]) if hist_prev else 0
        if epoca_inicial >= epocas_totales:
            print(f"[Entrenamiento] Ya se completaron {epoca_inicial}/{epocas_totales} épocas en '{dir_salida.name}'.")
            return
        print(f"[Modelo] Reanudando desde época {epoca_inicial} ({ruta_ultimo.name})...")
        with tf.keras.utils.custom_object_scope(custom_objects):
            model = tf.keras.models.load_model(ruta_ultimo)
    else:
        model = transformer(
            int(config["num_layers"]), int(config["num_heads"]), seq_len, key_dim,
            int(config["ff_dim"]), vocab_size_en, vocab_size_fr, float(config["dropout"]),
        )
        lr = CustomSchedule(key_dim, warmup_steps=int(config.get("warmup_steps", 4000)))
        optimizer = tf.keras.optimizers.Adam(lr, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
        model.compile(loss=masked_loss, optimizer=optimizer, metrics=[masked_accuracy])

    muestras_val = random.Random(int(config.get("semilla_aleatoria", 42))).sample(
        val_pairs, min(int(config.get("cantidad_ejemplos_validacion", 10)), len(val_pairs))
    )
    callback = SeguimientoValidacionCallback(
        dir_salida, epocas_totales, int(config.get("frecuencia_checkpoint", 5)),
        muestras_val, eng_vectorizer, fra_vectorizer, seq_len, hist_prev, evol_prev,
    )
    model.fit(train_ds, epochs=epocas_totales, initial_epoch=epoca_inicial, validation_data=val_ds, callbacks=[callback])


if __name__ == "__main__":
    main()
