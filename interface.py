import pygame
import math
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

try:
    ld = np.load("RedeNeural.npz")
    W_h = ld['W_h']
    b_h = ld['b_h']
    W_h2 = ld['W_h2']
    b_h2 = ld['b_h2']
    W_o = ld['W_o']
    b_o = ld['b_o']
    print("rede neural carregada")
except FileNotFoundError:
    print("arquivo não encontrado.")
    W_h, b_h = np.random.randn(5, 4), np.zeros((1, 4))
    W_h2, b_h2 = np.random.randn(4, 5), np.zeros((1, 5))
    W_o, b_o = np.random.randn(5, 3), np.zeros((1, 3))

def resposta(inp):
    z_h = np.dot(inp, W_h) + b_h
    a_h = sigmoid(z_h)

    z_h2 = np.dot(a_h, W_h2) + b_h2
    a_h2 = sigmoid(z_h2)

    z_o = np.dot(a_h2, W_o) + b_o
    prev = sigmoid(z_o)

    decisao = np.argmax(prev[0])
    return decisao, prev[0]

pygame.init()
LARGURA, ALTURA = 800, 600
tela = pygame.display.set_mode((LARGURA, ALTURA))
pygame.display.set_caption("Veículo autonomo - Rede Neural")
relogio = pygame.time.Clock()

BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)
VERMELHO = (255, 0, 0)
AZUL = (0, 100, 255)

carro_w, carro_h = 40, 60
carro_x = LARGURA // 2 - carro_w // 2
carro_y = ALTURA // 2 - carro_h // 2

obstaculos = [
    pygame.Rect(300, -100, 50, 50),
    pygame.Rect(450, -300, 60, 40),
    pygame.Rect(200, -500, 80, 50)
]
velocidade_obstaculos = 4

angulos_sensores = [-90, -45, 0, 45, 90]
ALCANCE_SENSOR = 200.0

rodando = True
fonte = pygame.font.SysFont(None, 24)

while rodando:
    tela.fill(BRANCO)

    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            rodando = False

    for obs in obstaculos:
        obs.y += velocidade_obstaculos
        if obs.y > ALTURA:
            obs.y = -100
            obs.x = np.random.randint(100, LARGURA - 100)

    valores_sensores = []
    pontos_fim_sensores = []  
    centro_carro = (carro_x + carro_w // 2, carro_y + carro_h // 2)

    for angulo in angulos_sensores:
        rad = math.radians(angulo - 90) 
        distancia_detectada = ALCANCE_SENSOR
        
        for d in range(0, int(ALCANCE_SENSOR), 5):
            px = centro_carro[0] + math.cos(rad) * d
            py = centro_carro[1] + math.sin(rad) * d
            
            ponto_colisao = False
            for obs in obstaculos:
                if obs.collidepoint(px, py):
                    distancia_detectada = d
                    ponto_colisao = True
                    break
            if ponto_colisao:
                break

        sensor_normalizado = distancia_detectada / ALCANCE_SENSOR
        valores_sensores.append(sensor_normalizado)

        fim_x = centro_carro[0] + math.cos(rad) * distancia_detectada
        fim_y = centro_carro[1] + math.sin(rad) * distancia_detectada
        pontos_fim_sensores.append((fim_x, fim_y))

    array_entrada = np.array([valores_sensores])
    decisao, probs = resposta(array_entrada)

    if decisao == 0 and carro_x > 50:   
        carro_x -= 5
    elif decisao == 2 and carro_x < LARGURA - 90: 
        carro_x += 5

    for obs in obstaculos:
        pygame.draw.rect(tela, PRETO, obs)

    for ponto_fim in pontos_fim_sensores:
        pygame.draw.line(tela, AZUL, centro_carro, ponto_fim, 2)

    rect_carro = pygame.Rect(carro_x, carro_y, carro_w, carro_h)
    pygame.draw.rect(tela, VERMELHO, rect_carro)

    txt_sensores = fonte.render(f"sensores: {np.round(valores_sensores, 2)}", True, PRETO)
    txt_saida = fonte.render(f"saidas [Esq, Fre, Dir]: {np.round(probs, 2)}", True, PRETO)

    tela.blit(txt_sensores, (10, 10))
    tela.blit(txt_saida, (10, 35))

    pygame.display.flip()
    relogio.tick(60)

pygame.quit()
