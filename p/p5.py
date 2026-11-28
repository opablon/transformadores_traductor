import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import tensorflow as tf
from tensorflow import math, matmul, reshape, shape, transpose, cast, float32
from tensorflow.keras.layers import Dense, Layer
#from keras.backend import softmax
#from keras import backend as K
from numpy import random

# Calcular la auto-atención
class AutoAtencion(Layer):
    def __init__(self, **kwargs):
        super(AutoAtencion, self).__init__(**kwargs)
 
    def call(self, consultas, claves, valores, d_k = 0, mascara_causal = None):
        # Calcular la entrada a la capa de softmax
        entrada_softmax = matmul(consultas, claves, transpose_b = True) / math.sqrt(cast(d_k, float32))
 
        # Aplicar la máscara causal
        if mascara_causal is not None:
            entrada_softmax += -1e9 * mascara_causal
 
        # Computing the weights by a softmax operation
        salida_softmax = tf.nn.softmax(entrada_softmax)
 
        # Computing the attention by a weighted sum of the value vectors
        return matmul(salida_softmax, valores)
 
# Multi auto-atención
class MultiAutoAtencion(Layer):
    def __init__(self, cabezales, d_k, d_v, d, **kwargs):
        super(MultiAutoAtencion, self).__init__(**kwargs)
        # Obtener la salida de la auto-atención
        self.atencion = AutoAtencion()  
        self.cabezales = cabezales
        self.d_k = d_k 
        self.d_v = d_v 
        self.d = d
        # Definir la transformaciones lineales que serán aprendidas
        self.W_q = Dense(d)
        self.W_k = Dense(d)
        self.W_v = Dense(d)
        self.W_o = Dense(d)
 
    def CambiarDimensionesTensor(self, x, cabezales, flag):
        if flag:
            # Luego del reshape y transpose el tensor tienen dimensiones 
            # (tam_lote, cabezales, lgt_sec, d)
            x = reshape(x, shape=(shape(x)[0], shape(x)[1], cabezales, self.d_k))
            x = transpose(x, perm=(0, 2, 1, 3))
        else:
            # Luego de transpose y reshape el tensor tiene dimensiones 
            # (tam_lote, lgt_sec, d)
            x = transpose(x, perm=(0, 2, 1, 3))
            x = reshape(x, shape=(shape(x)[0], shape(x)[1], self.d))
        return x
 
    def call(self, x_q, x_k, x_v, mascara_causal = None):
        # Calcular X W^Q (usando self.Wq(x)) y
        # cambiar las dimensiones del tensor para poder calcular
        # todos los cabezales simultáneamente 
        # El tensor resultante tendrá dimensiones (tam_lote, cabezales, lgt_sec, d_k)
        q_dim_nuevas = self.CambiarDimensionesTensor(self.W_q(x_q), self.cabezales, True)
 
        # Idem con X W^K
        k_dim_nuevas = self.CambiarDimensionesTensor(self.W_k(x_k), self.cabezales, True)
 
        # Idem con X W^V
        v_dim_nuevas = self.CambiarDimensionesTensor(self.W_v(x_v), self.cabezales, True)
 
        # Calcular la AutoAtencion basado en Q, K y V con sus dimensiones nuevas
        # El tensor resultante tendrá dimensiones (tam_lote, cabezales, lgt_sec, d_v)
        salida = self.atencion(q_dim_nuevas, k_dim_nuevas, v_dim_nuevas, d_k = self.d_k, mascara_causal = mascara_causal)
 
        # Organizar las salidas de cada cabezal concatenándolas
        # El tensor resultante tendrá dimensiones (tam_lote, lgt_sec, cabezales * d_v)
        salida_concatenada = self.CambiarDimensionesTensor(salida, self.cabezales, False)
 
        # Aplicar la transformación lineal que lleva la salida a
        # un tensor de dimensiones (tam_lote, lgt_sec, d)
        return self.W_o(salida_concatenada)
    
def main():
    # Máxima longitu de la secuencia de entrada  
    lgt_sec = 5
    # Cantidad de cabezales de la capa de multi auto atención
    cabezales = 8
    # Tamaño de los vectores q, k y v
    d_k = 64
    d_v = 64
    # Tamaño de la representación contextual (embedding)
    d = 512
    # Tamaño del lote de entrada
    tam_lote = 64
    # Generar un lote de entrada al azar
    x = random.random((tam_lote, lgt_sec, d))
     
    multi_auto_atencion = MultiAutoAtencion(cabezales, d_k, d_v, d)
    salida_capa_auto_atencion = multi_auto_atencion(x, x, x)
    print(salida_capa_auto_atencion)

if __name__ == "__main__":
    main()
