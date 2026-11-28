from tensorflow.keras.layers import LayerNormalization, Layer, Dense, ReLU, Dropout
from p5 import MultiAutoAtencion
from p4 import EmbeddingPosicionales, PositionEmbeddingFixedWeights
from numpy import random


# Implementar conexiones residuales y normalización
class Normalizacion(Layer):
    def __init__(self, **kwargs):
        super(Normalizacion, self).__init__(**kwargs)
        self.capa_normalizacion = LayerNormalization()
 
    def call(self, x, x_previa):
        # Recordar que x y x_previa deben tener las mismas dimensiones
        adicion = x + x_previa
 
        # Aplicar la normalización
        return self.capa_normalizacion(adicion)
 
# Implementar perceptron multicapa
class PMC(Layer):
    def __init__(self, d_ff, d, **kwargs):
        super(PMC, self).__init__(**kwargs)
        self.capa_1 = Dense(d_ff)  
        self.capa_2 = Dense(d)
        # Definir la función de activación de la capa intermedia
        # No tiene que ser necesariamente ReLU
        self.fcn_activacion = ReLU()
 
    def call(self, x):
        # Calcular la salida del PMC
        salida_capa_1 = self.capa_1(x)
 
        return self.capa_2(self.fcn_activacion(salida_capa_1))
 
# Implementar capa de codificador
class CapaCodificador(Layer):
    def __init__(self, cabezales, d_k, d_v, d, d_ff, tasa_de_dropout, **kwargs):
        super(CapaCodificador, self).__init__(**kwargs)
        self.capa_multi_auto_atencion = MultiAutoAtencion(cabezales, d_k, d_v, d)
        self.capa_dropout_1 = Dropout(tasa_de_dropout)
        self.capa_normalizacion_1 = Normalizacion()
        self.capa_PMC = PMC(d_ff, d)
        self.capa_dropout_2 = Dropout(tasa_de_dropout)
        self.capa_normalizacion_2 = Normalizacion()
 
    def call(self, x, mascara_relleno, training = True):
        # Obtener la salida de la capa de multi auto atención
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_multi_auto_atencion = self.capa_multi_auto_atencion(x, x, x, mascara_relleno)
 
        # Obtener la salida de la capa de dropout 1
        salida_dropout_1 = self.capa_dropout_1(salida_multi_auto_atencion, training=training)
 
        # Obtener la salida de la capa de normalización 1 (que incluye la conexión residual)
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_normalizacion_1 = self.capa_normalizacion_1(x, salida_dropout_1)
 
        # Obtener la salida del PMC
        # Esta capa debe producir una salida con dimensiones (tam_lote, lgt_sec, d)
        salida_PMC = self.capa_PMC(salida_normalizacion_1)
 
        # Obtener la salida de la capa de dropout 2
        salida_dropout_2 = self.capa_dropout_2(salida_PMC, training=training)
 
        # Obtener la salida de la capa de normalización 2 (que incluye la conexión residual)
        return self.capa_normalizacion_2(salida_normalizacion_1, salida_dropout_2)
 
# Implementar Codificador
class Codificador(Layer):
    def __init__(self, tam_vocabulario, lgt_sec, cabezales, d_k, d_v, d, d_ff, ctd_bloques, tasa_de_dropout, **kwargs):
        super(Codificador, self).__init__(**kwargs)
        self.capa_entrada = PositionEmbeddingFixedWeights(lgt_sec, tam_vocabulario, d)
        self.dropout = Dropout(tasa_de_dropout)
        self.capas_de_codificacion = [CapaCodificador(cabezales, d_k, d_v, d, d_ff, tasa_de_dropout) for _ in range(ctd_bloques)]
 
    def call(self, entrada, mascara_de_relleno, aprender = True):
        # Generar el embedding posicional
        entrada_completa = self.capa_entrada(entrada)
        # Expected output shape = (batch_size, sequence_length, d_model)
 
        # Obtener la salida de la capa de dropout
        x = self.dropout(entrada_completa, training = aprender)
 
        # Pass on the positional encoded values to each encoder layer
        for i, capa in enumerate(self.capas_de_codificacion):
        #for capa in self.capas_de_codificacion:
            # Comenté el print de la línea de abajo
            #print(i)
            x = capa(x, mascara_de_relleno, training = aprender)
 
        return x
    

def main():
    # Tamaño del vocabulario en cantidad de palabras
    tam_vocabulario = 20
    # Máxima longitud de la secuencia de entrada
    lgt_sec = 5
    # Cantidad de cabezales
    cabezales = 8
    d_k = 64
    d_v = 64
    # Cantidad de unidades de la capa oculta del PMC cuya salida es la salida de 
    # cada capa de codificación
    d_ff = 2048
    d = 512
    # Cantidad de bloques de codificación apilados
    ctd_bloques = 6
     
    tam_lote = 64
    # Frecuencia con la que se descartan las entradas de una capa de dropout
    tasa_de_dropout = 0.1
    
    entrada = random.random((tam_lote, lgt_sec))
     
    codificador = Codificador(tam_vocabulario, lgt_sec, cabezales, d_k, d_v, d, d_ff, ctd_bloques, tasa_de_dropout)
    print(codificador(entrada, None, True))
    
if __name__ == "__main__":
    main()
