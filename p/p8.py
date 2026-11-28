from p6 import Codificador
from p7 import Decodificador
from tensorflow import data, math, cast, float32, linalg, ones, maximum, newaxis
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense
from p10 import PrepareDataset

class Transformador(Model):
    def __init__(self, tam_vocabulario_cod, tam_vocabulario_dec, lgt_sec_cod, lgt_sec_dec, 
                 cabezales, d_k, d_v, d, d_ff_inner, ctd_bloques, tasa_de_dropout, **kwargs):
        super(Transformador, self).__init__(**kwargs)

        # Crear el codificador
        self.codificador = Codificador(tam_vocabulario_cod, lgt_sec_cod, cabezales, 
                                       d_k, d_v, d, d_ff_inner, ctd_bloques, tasa_de_dropout)

        # Crear el decodificador
        self.decodificador = Decodificador(tam_vocabulario_dec, lgt_sec_dec, cabezales, 
                                           d_k, d_v, d, d_ff_inner, ctd_bloques, tasa_de_dropout)

        # Crear la capa de salida con una cantidad de unidades enorme, es decir,
        # una por cada palabra del vocabulario del decodificador
        self.ultima_capa_decodificador = Dense(tam_vocabulario_dec)

    def MascaraRelleno(self, entrada):
        # Crear una máscara que tendrá un 1 en cada lugar de la secuencia de
        # entrada donde hay un cero
        mascara = math.equal(entrada, 0)
        mascara = cast(mascara, float32)

        # Agrega dos dimensiones más al tensor mascara
        return mascara[:, newaxis, newaxis, :]

    def MascaraCausal(self, tam):
        # Crear una máscara cuadrada (tam x tam) que tiene 0 en 
        # la matriz triangular superior
        mascara = 1 - linalg.band_part(ones((tam, tam)), -1, 0)

        return mascara

    def call(self, entrada_cod, entrada_dec, aprender = True):

        # Crear una máscara de relleno para la entrada del codificador 
        mascara_relleno_cod = self.MascaraRelleno(entrada_cod)

        # Create and combine padding and look-ahead masks to be fed into the decoder
        # Crear una máscara de relleno para la entrada del codificador 
        mascara_relleno_dec = self.MascaraRelleno(entrada_dec)
        mascara_causal_dec = self.MascaraCausal(entrada_dec.shape[1])
        mascara_causal_dec = maximum(mascara_relleno_dec, mascara_causal_dec)

        # Obtener la salida del codificador
        salida_cod = self.codificador(entrada_cod, mascara_relleno_cod, aprender = aprender)

        # Obtener la salida del decodificador
        salida_dec = self.decodificador(entrada_dec, salida_cod, mascara_causal_dec, 
                                  mascara_relleno_cod, aprender = aprender)

        # Obtener la salida de la última capa del decodificador
        salida = self.ultima_capa_decodificador(salida_dec)

        return salida


def main():
    tam_vocabulario_cod = 20
    tam_vocabulario_dec = 20
    
    cabezales = 8
    d_k = 64
    d_v = 64
    d_ff = 2048
    d = 512
    ctd_bloques = 6
    tam_bloque = 1
    tasa_de_dropout = 0.1
    
    dataset = PrepareDataset()
    trainX, trainY, train_orig, lgt_sec_cod, lgt_sec_dec, tam_vocabulario_cod, tam_vocabulario_dec = dataset('ing-esp.pkl')
    # Create modellgt_sec_cod
    transformador = Transformador(tam_vocabulario_cod, tam_vocabulario_dec, lgt_sec_cod, 
                                      lgt_sec_dec, cabezales, d_k, d_v, d, d_ff, ctd_bloques, 
                                      tasa_de_dropout)
    # Prepare the dataset batches
    train_dataset = data.Dataset.from_tensor_slices((trainX, trainY))
    train_dataset = train_dataset.batch(tam_bloque)
    
    for step, (train_batchX, train_batchY) in enumerate(train_dataset):
        # Define the encoder and decoder inputs, and the decoder output
        #encoder_input = train_batchX[:, 1:]
        #decoder_input = train_batchY[:, :-1]
        #decoder_output = train_batchY[:, 1:]
        encoder_input = train_batchX[:, 1:]
        decoder_input = train_batchY[:, :-1]
        decoder_output = train_batchY[:, 1:]
        #, decoder_output)
        salida = transformador(encoder_input, decoder_input, False)
if __name__ == "__main__":
    main()
