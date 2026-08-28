# Etapas de cálculo da rede neural
# 
# 1 - Forward Propagation - uma combinação linear Z que recebe a multiplicação 
#     da entrada X pelos pesos W somado ao viés b:
#       z = X * W + b
#     e passamos o valor de z para a função de ativação sigmoid:
#       a = sigmoid(z) = 1 / (1 + e^-z)
# 
# 2 - Cálculo do Erro - para medir a diferença entre a saída predita a
#     e o resultado real esperado (y):
#       Erro = 1/2 * SOMATÓRIO(y - a)²
#
# 3 - Backpropagation - retropropagamos o erro ajustando as variáveis que mais 
#     influenciaram o resultado incorreto:
#      - Usamos a regra da cadeia para calcular a derivada do erro em relação a cada peso.
#      - A derivada da sigmoid usando a própria saída ativada a é:
#          sigmoid_derivative(a) = a * (1 - a)
#      - O gradiente delta (d) de cada camada é calculado multiplicando o erro 
#        propagado pela derivada da ativação:
#          d  = (y - a) * sigmoid_derivative(a)
#          d = (d * W.T) * sigmoid_derivative(a)
# 
# 4 - atualização de pesos W e Vieses b - Os parâmetros são ajustados na 
#     direção do gradiente multiplicados pela taxa de aprendizado:
#      - W = W + (entrada.T * d) * alpha
#      - b = b + SOMATÓRIO(d) * alpha
#

import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoidDerivative(a):
    return a * (1.0 - a)

X = np.array([
    [1.0, 1.0, 1.0, 1.0, 1.0], 
    [0.1, 0.2, 0.8, 1.0, 1.0], 
    [1.0, 1.0, 0.8, 0.3, 0.2], 
    [0.9, 0.8, 0.2, 0.2, 0.3], 
    [0.3, 0.2, 0.2, 0.8, 0.9], 
    [0.4, 0.5, 0.1, 0.8, 0.9], 
    [0.9, 0.8, 0.1, 0.5, 0.4], 
    [0.5, 0.1, 0.7, 0.9, 1.0], 
    [1.0, 0.9, 0.7, 0.1, 0.5], 
])

y = np.array([
    [0, 1, 0],  
    [0, 0, 1], 
    [1, 0, 0], 
    [1, 0, 0],  
    [0, 0, 1],  
    [0, 0, 1],  
    [1, 0, 0],  
    [0, 0, 1],  
    [1, 0, 0],  
])

np.random.seed(42)

input_n = 5
hidden_n = 4
hidden_n2 = 5
output_n = 3

limit_h = np.sqrt(6.0 / (input_n + hidden_n))
W_h = np.random.uniform(-limit_h, limit_h, size=(input_n, hidden_n))
b_h = np.zeros((1, hidden_n))

limit_h2 = np.sqrt(6.0 / (hidden_n + hidden_n2))
W_h2 = np.random.uniform(-limit_h2, limit_h2, size=(hidden_n, hidden_n2))
b_h2 = np.zeros((1, hidden_n2))

limit_o = np.sqrt(6.0 / (hidden_n2 + output_n))
W_o = np.random.uniform(-limit_o, limit_o, size=(hidden_n2, output_n))
b_o = np.zeros((1, output_n))

learning_rate = 0.5
epochs = 100000

for epoch in range(epochs):

    z_h = np.dot(X, W_h) + b_h
    a_h = sigmoid(z_h)

    z_h2 = np.dot(a_h, W_h2) + b_h2
    a_h2 = sigmoid(z_h2)

    z_o = np.dot(a_h2, W_o) + b_o
    a_o = sigmoid(z_o)

    erro_o = y - a_o
    d_o = erro_o * sigmoidDerivative(a_o)

    erro_h2 = np.dot(d_o, W_o.T)
    d_h2 = erro_h2 * sigmoidDerivative(a_h2)

    erro_h = np.dot(d_h2, W_h2.T)
    d_h = erro_h * sigmoidDerivative(a_h)

    W_o += np.dot(a_h2.T, d_o) * learning_rate
    b_o += np.sum(d_o, axis=0, keepdims=True) * learning_rate

    W_h2 += np.dot(a_h.T, d_h2) * learning_rate
    b_h2 += np.sum(d_h2, axis=0, keepdims=True) * learning_rate

    W_h += np.dot(X.T, d_h) * learning_rate
    b_h += np.sum(d_h, axis=0, keepdims=True) * learning_rate

np.savez(
    'RedeNeural.npz',
    W_h=W_h, 
    b_h=b_h, 
    W_h2=W_h2, 
    b_h2=b_h2, 
    W_o=W_o, 
    b_o=b_o
)

print("treinamento salvo.")
