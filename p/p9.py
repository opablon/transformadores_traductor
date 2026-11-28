import string
import re
from pickle import dump
from unicodedata import normalize
from numpy import array

# Leer un documento de texto
def LeerArchivo(filename):
	file = open(filename, mode='rt', encoding='utf-8')
	text = file.read()
	file.close()
	return text

# Separar el documento en oraciones
def ObtenerPares(doc):
	lineas = doc.strip().split('\n')
	pares = [linea.split('\t') for linea in  lineas]
	return pares

# Limpiar
def LimpiarPares(lineas):
	limpiado = list()
	# Preparar la expresión regular 
	re_imprimible = re.compile('[^%s]' % re.escape(string.printable))
	# Preparar la tabla de traducción para remover la puntuación
	tabla = str.maketrans('', '', string.punctuation)
	for par in lineas:
		par_limpio = list()
		for linea in par:
			# Normalizar la representación de caracteres
			linea = normalize('NFD', linea).encode('ascii', 'ignore')
			linea = linea.decode('UTF-8')
			# Separar las palabras
			linea = linea.split()
			# Pasar aminúsculas
			linea = [palabra.lower() for palabra in linea]
			# Removar puntuación en cada token
			linea = [palabra.translate(tabla) for palabra in linea]
			# Remover los caracteres que no se pueden imprimir
			linea = [re_imprimible.sub('', cadena) for cadena in linea]
			# Remover los tokens que contienen números
			linea = [palabra for palabra in linea if palabra.isalpha()]
			# Poner en un string
			par_limpio.append(' '.join(linea))
		limpiado.append(par_limpio)
	return array(limpiado)

# Guardar en un archivo
def GuardarArchivo(oraciones, nombre_archivo):
	dump(oraciones, open(nombre_archivo, 'wb'))
	print('Guardado en : %s' % nombre_archivo)

# Leer el conjunto de datos
nombre_archivo = 'spa-1000.txt' #'spa.txt'
texto = LeerArchivo(nombre_archivo)
# Separar en pares
pares = ObtenerPares(texto)
# Limpiar oraciones
pares_limpiados = LimpiarPares(pares)
# Guardar los pares limpiados en un archivo
GuardarArchivo(pares_limpiados, 'ing-esp.pkl')
# Pispear lo que se obtuvo
for i in range(100):
	print('[%s] => [%s]' % (pares_limpiados[i,0], pares_limpiados[i,1]))