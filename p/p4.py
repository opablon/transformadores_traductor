# -*- coding: utf-8 -*-
"""
Created on Sun Jun  8 16:09:55 2025

@author: Usuario
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Embedding, Layer


class PositionEmbeddingFixedWeights(Layer):
    def __init__(self, sequence_length, vocab_size, output_dim, **kwargs):
        super(PositionEmbeddingFixedWeights, self).__init__(**kwargs)
        word_embedding_matrix = self.get_position_encoding(vocab_size, output_dim)   
        position_embedding_matrix = self.get_position_encoding(sequence_length, output_dim)                                          
        self.word_embedding_layer = Embedding(
            input_dim=vocab_size, output_dim=output_dim,
            weights=[word_embedding_matrix],
            trainable=False
        )
        self.position_embedding_layer = Embedding(
            input_dim=sequence_length, output_dim=output_dim,
            weights=[position_embedding_matrix],
            trainable=False
        )
             
    def get_position_encoding(self, seq_len, d, n=10000):
        P = np.zeros((seq_len, d))
        for k in range(seq_len):
            for i in np.arange(int(d/2)):
                denominator = np.power(n, 2*i/d)
                P[k, 2*i] = np.sin(k/denominator)
                P[k, 2*i+1] = np.cos(k/denominator)
        return P


    def call(self, inputs):        
        position_indices = tf.range(tf.shape(inputs)[-1])
        embedded_words = self.word_embedding_layer(inputs)
        embedded_indices = self.position_embedding_layer(position_indices)
        return embedded_words + embedded_indices

def matriz_embedding_posicion(L, d, n=10000):
    """
    Crear una matriz de vectores de embedding posicionales
    Args:
    L: Es la cantidad de tokens en la entrda
    d: dimensión del vector en reales con lo que se representa el embedding
    n: Constante que puede ser 10000
    Retorna:
        Una matriz que tiene L filas y d columnas.
        En cada embedding, 
            - el elemento (k,2i) tiene el valor sen(k/n^(2i/d))
            - el elemento (k,2i+1) tiene el valor cos(k/n^(2i/d))
    """
    # Ojo, d necesita ser par
    assert d % 2 == 0, "d necesita ser par"
    d2 = d//2
    P = np.zeros((L, d))
    k = np.arange(L).reshape(-1, 1) # vector columna
    i = np.arange(d2).reshape(1, -1) # vector fila
    # El '-' es porque esta cuenta se hace en el donominador n**(2*i/d)
    denom = np.power(n, -i/d2) 
    args = k * denom # (L,d) matrix
    P[:, ::2] = np.sin(args)
    P[:, 1::2] = np.cos(args)
    return P

class EmbeddingPosicionales(tf.keras.layers.Layer):
    """
    Positional embedding layer. Assume tokenized input, transform into
    embedding and returns positional-encoded output.
    """
    def __init__(self, lgt_sec, tam_vocabulario, dim_vector_embedding, **kwargs):
        """
        Args:
        lgt_sec: ctd de tokens en la entrada
        tam_vocabulario: Cardinal del vocabulario, para construir 
        la matriz de embedding posicionales
        dim_vector_embedding: dimensión del vector de embedding, para construir 
        la matriz de embedding posicionales
        """
        super().__init__(**kwargs)
        self.lgt_sec = lgt_sec
        self.tam_vocabulario = tam_vocabulario
        self.dim_vector_embedding = dim_vector_embedding 
        # La capa embedding convierte los tokens de enteros a 
        # tokens en vectores en los reales
        # Ver referencia [1] abajo de todo 
        self.token_embeddings = tf.keras.layers.Embedding(
        input_dim = tam_vocabulario, output_dim = dim_vector_embedding, mask_zero=True)
        
        # Generar la matriz de vectores de embeddings posicionales
        matriz = matriz_embedding_posicion(lgt_sec, dim_vector_embedding)
        self.embedding_posicionales = tf.constant(matriz, dtype="float32")
    
    def call(self, inputs):
        """
        Los tokens de entrada son converitods en vectores de reales y sumados a
        los embedding posicionales
        """
        # Pedir a la capa de Embedding (que se instanció en token_embeddings)
        # produzca los vectores de embeddings 
        embedded_tokens = self.token_embeddings(inputs)
        # Fijarse acá lo siguiente
        # embedded_tokens es un tensor de tam_lote x lgt_sec x d
        # y matriz es un tensor de lgt_sec x d
        # Luego hay que leer del shape de inputs el tam_lote
        # y repetir la matriz tam_lote para que cuando sume
        # no haya problemas con las dimensiones
        # Sumar los embeddings posicionales
        este_tam_lote = embedded_tokens.shape[0]
        return embedded_tokens + self.embedding_posicionales
    
    # this layer is using an Embedding layer, which can take a mask
    # see https://www.tensorflow.org/guide/keras/masking_and_padding#passing_mask_tensors_directly_to_layers

    def compute_mask(self, *args, **kwargs):
        return self.token_embeddings.compute_mask(*args, **kwargs)
    
    def get_config(self):
        # to make save and load a model using custom layer possible
        config = super().get_config()
        config.update({
        "lgt_sec": self.lgt_sec,
        "tam_vocabulario": self.tam_vocabulario,
        "dim_vector_embedding": self.dim_vector_embedding,
        })
        return config
    
def main():
    #Leer los dataset de entrenamiento y validación
    data_set_entr = tf.data.Dataset.load("entrenamiento.dataset")
    data_set_vali = tf.data.Dataset.load("validacion.dataset")
    
    tam_vocabulario_ing = 10000
    lgt_sec = 20
    # Testear el dataset de entrenamiento
    for inputs, targets in data_set_entr.take(1):
        print(inputs["entradas_encoder"])
        embedding_ing = EmbeddingPosicionales(lgt_sec, tam_vocabulario_ing, 
                                         dim_vector_embedding = 512)
        emb_ing = embedding_ing(inputs["entradas_encoder"])
        print(emb_ing.shape)
        print(emb_ing._keras_mask)
    
if __name__ == "__main__":
    main()

# [1] Una capa de embedding se llama siguiendo
# tf.keras.layers.Embedding(
#     input_dim,
#     output_dim,
#     embeddings_initializer='uniform',
#     embeddings_regularizer=None,
#     embeddings_constraint=None,
#     mask_zero=False,
#     weights=None,
#     lora_rank=None,
#     **kwargs
# )
# Si uno ya posee los embedding debde incluir en la llamada
# weights = E
# donde E es la matriz con las representaciones contextuales obtenidas,
# por ejemplo, con CBOW
# Por otro lado, si desea que la matriz original no se modifique, pero
# si se actulicen las representaciones contextuales, puede activar LoRa 
# indicando el rango interno de las matrices A y B cuyo producto
# se sumará a los weights originalmente seteados con E

