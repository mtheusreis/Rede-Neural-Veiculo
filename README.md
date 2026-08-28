# Rede Neural MLP de um Veículo autônomo  - IA

Uma implementação em Python de uma Rede Neural Artificial MLP desenvolvida puramente com NumPy, integrada a um ambiente de simulação 2D em tempo real.
O projeto demonstra a aplicação prática dos algoritmos de Forward Propagation e Backpropagation para a tomada de decisão autônoma de um veículo desviando de obstáculos móveis.

---

## Arquitetura da Rede Neural

A rede neural possui uma arquitetura com 4 camadas inteiramente conectadas:

1. **Camada de Entrada:** 5 neurônios representando as leituras normalizadas de 5 sensores de distância do veículo.
2. **Primeira Camada Oculta:** 4 neurônios com função de ativação Sigmoid.
3. **Segunda Camada Oculta:** 5 neurônios com função de ativação Sigmoid.
4. **Camada de Saída:** 3 neurônios com função de ativação Sigmoid representando os comandos de direção:
   - **0:** Mover para a esquerda
   - **1:** Manter em frente
   - **2:** Mover para a direita

---

## Matemática e Etapas de Cálculo

### 1. Forward Propagation

Para cada camada da rede, calcula-se primeiro a combinação linear $z$ das entradas ativadas da camada anterior ($a$) multiplicadas pela matriz de pesos ($W$) e somadas ao vetor de viés ($b$):

$$z = X \cdot W + b$$

Em seguida, o resultado passa pela função de ativação logística Sigmoid para introduzir não-linearidade:

$$a = \text{sigmoid}(z) = \frac{1}{1 + e^{-z}}$$

### 2. Cálculo do Erro

O erro da rede é mensurado comparando o resultado predito pela camada de saída ($a_o$) com o resultado esperado ($y$) através do Erro Quadrático Médio (MSE):

$$\text{Erro} = \frac{1}{2} \sum (y - a_o)^2$$

### 3. Backpropagation (Retropropagação)

Calcula-se a contribuição de cada peso no erro total utilizando a regra da cadeia. A derivada da função de ativação Sigmoid é expressa diretamente a partir da sua saída ativada ($a$):

$$\text{sigmoid}'(z) = a \cdot (1 - a)$$

Os gradientes locais ($\delta$) são retropropagados da camada de saída até a camada de entrada:

$$\delta_o = (y - a_o) \odot (a_o \cdot (1 - a_o))$$
$$\delta_{h2} = (\delta_o \cdot W_o^T) \odot (a_{h2} \cdot (1 - a_{h2}))$$
$$\delta_h = (\delta_{h2} \cdot W_{h2}^T) \odot (a_h \cdot (1 - a_h))$$

### 4. Atualização dos Pesos e Vieses

Os parâmetros da rede são ajustados na direção do gradiente multiplicados pela taxa de aprendizado ($\alpha$):

$$W \leftarrow W + \alpha \cdot (\text{entrada}^T \cdot \delta)$$
$$b \leftarrow b + \alpha \cdot \sum \delta$$

---

## Simulação Gráfica

O ambiente gráfico em Pygame executa uma simulação visual com resposta em tempo real da rede com os objetos.

---

## Estrutura do Repositório

* `redeneural.py`: script responsável pelo treinamento offline da rede neural via Backpropagation e exportação das matrizes otimizadas para o arquivo `RedeNeural.npz`.
* `interface.py`: script contendo a simulação gráfica, leitura dos sensores e execução da inferência da rede em tempo real.
* `RedeNeural.npz`: Arquivo compactado contendo os tensores de pesos ($W_h, W_{h2}, W_o$) e vieses ($b_h, b_{h2}, b_o$) treinados.
