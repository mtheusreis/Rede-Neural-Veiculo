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
L, A = 800, 600
t = pygame.display.set_mode((L, A))
pygame.display.set_caption("Veículo autonomo - Rede Neural")
re = pygame.time.Clock()

C_F = (18, 18, 24)
C_P = (24, 25, 32)
C_L = (40, 42, 54)
C_O = (32, 34, 44)
C_V = (235, 50, 70)
C_S = (46, 213, 115)
C_T = (220, 225, 235)
C_B = (180, 40, 60)

c_w, c_h = 40, 60
c_x = L // 2 - c_w // 2
c_y = A // 2 - c_h // 2

o = [
    pygame.Rect(300, -100, 50, 50),
    pygame.Rect(450, -300, 60, 40),
    pygame.Rect(200, -500, 80, 50)
]
v_o = 4

a_s = [-90, -45, 0, 45, 90]
A_S = 200.0

ro = True
f = pygame.font.SysFont("Consolas", 18)

while ro:
    t.fill(C_F)
    pygame.draw.rect(t, C_P, (50, 0, L - 100, A))
    pygame.draw.line(t, C_L, (50, 0), (50, A), 2)
    pygame.draw.line(t, C_L, (L - 50, 0), (L - 50, A), 2)

    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            ro = False

    for ob in o:
        ob.y += v_o
        if ob.y > A:
            ob.y = -100
            ob.x = np.random.randint(60, L - 140)

    v_s = []
    p_f_s = []  
    c_c = (c_x + c_w // 2, c_y + c_h // 2)

    for an in a_s:
        rad = math.radians(an - 90) 
        d_d = A_S
        
        for d in range(0, int(A_S), 5):
            px = c_c[0] + math.cos(rad) * d
            py = c_c[1] + math.sin(rad) * d
            
            p_c = False
            for ob in o:
                if ob.collidepoint(px, py):
                    d_d = d
                    p_c = True
                    break
            if p_c:
                break

        s_n = d_d / A_S
        v_s.append(s_n)

        f_x = c_c[0] + math.cos(rad) * d_d
        f_y = c_c[1] + math.sin(rad) * d_d
        p_f_s.append(((f_x, f_y), s_n))

    a_e = np.array([v_s])
    d, pr = resposta(a_e)

    if d == 0 and c_x > 50:   
        c_x -= 5
    elif d == 2 and c_x < L - 50 - c_w: 
        c_x += 5

    for p_f, dist_norm in p_f_s:
        cor_raio = C_B if dist_norm < 0.4 else C_S
        pygame.draw.line(t, cor_raio, c_c, p_f, 1)
        pygame.draw.circle(t, cor_raio, (int(p_f[0]), int(p_f[1])), 3)

    for ob in o:
        pygame.draw.rect(t, C_O, ob, border_radius=6)
        pygame.draw.rect(t, C_B, ob, width=1, border_radius=6)

    r_c = pygame.Rect(c_x, c_y, c_w, c_h)
    pygame.draw.rect(t, C_V, r_c, border_radius=8)
    r_detalhe = pygame.Rect(c_x + 6, c_y + 12, c_w - 12, 18)
    pygame.draw.rect(t, (35, 38, 48), r_detalhe, border_radius=4)

    t_s = f.render(f"sensores: {np.round(v_s, 2)}", True, C_T)
    t_sa = f.render(f"saidas:   {np.round(pr, 2)}", True, C_V)

    t.blit(t_s, (15, 15))
    t.blit(t_sa, (15, 38))

    pygame.display.flip()
    re.tick(60)

pygame.quit()
