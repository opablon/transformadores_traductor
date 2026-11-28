from tensorflow.keras.layers import LayerNormalization, Layer, Dense, ReLU, Dropout
from p5 import MultiAutoAtencion
from p4 import EmbeddingPosicionales, PositionEmbeddingFixedWeights
from numpy import random
from p6 import Normalizacion, PMC

# Implementar capa del decodificador
class CapaDecodificador(Layer):
    def __init__(self, cabezales, d_k, d_v, d, d_ff, tasa_de_dropout, **kwargs):
        super(CapaDecodificador, self).__init__(**kwargs)
        self.capa_multi_auto_atencion_1 = MultiAutoAtencion(cabezales, d_k, d_v, d)
        self.capa_dropout_1 = Dropout(tasa_de_dropout)
        self.capa_normalizacion_1 = Normalizacion()
        self.capa_multi_auto_atencion_2 = MultiAutoAtencion(cabezales, d_k, d_v, d)
        self.capa_dropout_2 = Dropout(tasa_de_dropout)
        self.capa_normalizacion_2 = Normalizacion()
        self.capa_PMC = PMC(d_ff, d)
        self.capa_dropout_3 = Dropout(tasa_de_dropout)
        self.capa_normalizacion_3 = Normalizacion()
 
    def call(self, x, salida_codificador, mascara_causal, mascara_de_relleno, aprender = True):
        # Obtener la salida de la capa de multi auto atención
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_multi_auto_atencion_1 = self.capa_multi_auto_atencion_1(x, x, x, mascara_causal)
 
        # Obtener la salida de la capa de dropout 1
        salida_dropout_1 = self.capa_dropout_1(salida_multi_auto_atencion_1, training = aprender)
 
        # Obtener la salida de la capa de normalización 1 (que incluye la conexión residual)
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_normalizacion_1 = self.capa_normalizacion_1(x, salida_dropout_1)
 
        # Followed by another multi-head attention layer
        salida_multi_auto_atencion_2 = self.capa_multi_auto_atencion_2(salida_normalizacion_1, 
            salida_codificador, salida_codificador, mascara_de_relleno)
 
        # Obtener la salida de la capa de dropout 2
        salida_dropout_2 = self.capa_dropout_2(salida_multi_auto_atencion_2, training = aprender)
 
        # Obtener la salida de la capa de normalización 2 (que incluye la conexión residual)
        salida_normalizacion_2 = self.capa_normalizacion_2(salida_normalizacion_1, salida_dropout_2)
 
        # Obtener la salida del PMC
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_PMC = self.capa_PMC(salida_normalizacion_2)
 
        # Obtener la salida de la capa de dropout 3
        salida_dropout_3 = self.capa_dropout_2(salida_PMC, training = aprender)
 
        # Obtener la salida de la capa de normalización 3 (que incluye la conexión residual)
        return self.capa_normalizacion_3(salida_normalizacion_2, salida_dropout_3)
 
# Implementar Decodificador
class Decodificador(Layer):
    def __init__(self, tam_vocabulario, lgt_sec, cabezales, d_k, d_v, d, d_ff, 
                 ctd_bloques, tasa_de_dropout, **kwargs):
        super(Decodificador, self).__init__(**kwargs)
        self.capa_entrada = PositionEmbeddingFixedWeights(lgt_sec, tam_vocabulario, d)
        self.capa_dropout = Dropout(tasa_de_dropout)
        self.capas_de_decodificacion = [
            CapaDecodificador(cabezales, d_k, d_v, d, d_ff, tasa_de_dropout) 
            for _ in range(ctd_bloques)]
    # Cambié el orden de los argumentos de la llamada del Decodificador
    # entrada_decodificador lo puse adelante y
    # salida_codificador lo puse segundo
    def call(self, entrada_decodificador, salida_codificador, 
             mascara_causal, mascara_de_relleno, aprender = True):
        # Generate the positional encoding
        entrada_completa = self.capa_entrada(entrada_decodificador)
        # Expected output shape = (number of sentences, sequence_length, d_model)
 
        # Add in a dropout layer
        x = self.capa_dropout(entrada_completa, training = aprender)
 
        # Pass on the positional encoded values to each encoder layer
        for i, capa in enumerate(self.capas_de_decodificacion):
            x = capa(x, salida_codificador, mascara_causal, mascara_de_relleno, aprender = aprender)
 
        return x

def main():
    tam_vocabulario_dec = 20  # Vocabulary size for the decoder
    lgt_sec = 5
    cabezales = 8
    d_k = 64
    d_v = 64
    d_ff = 2048
    d = 512
    ctd_bloques = 6
     
    tam_lote = 64
    tasa_de_dropout= 0.1
     
    entrada = random.random((tam_lote, lgt_sec))
    salida_codificador = random.random((tam_lote, lgt_sec, d))
     
    decodificador = Decodificador(tam_vocabulario_dec, lgt_sec, cabezales, d_k, d_v, 
                                  d, d_ff, ctd_bloques, tasa_de_dropout)
    print(decodificador(entrada, salida_codificador, None, None, True))
    
if __name__ == "__main__":
    main()
