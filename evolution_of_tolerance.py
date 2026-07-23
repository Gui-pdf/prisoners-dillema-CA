import pygame
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ==========================================
# 1. CONFIGURAÇÕES E ESTADO GLOBAL
# ==========================================
LARGURA, ALTURA = 800, 800
TAMANHO_CELULA = 10
LARGURA_GRADE = LARGURA // TAMANHO_CELULA
ALTURA_GRADE = ALTURA // TAMANHO_CELULA

# Códigos das Estratégias
ESTRATEGIA_C = 0       # Cooperador Puro
ESTRATEGIA_D = 1       # Defector
ESTRATEGIA_TFT = 2     # Tit-for-Tat
ESTRATEGIA_TF2T = 3    # Tit-for-Two-Tats
ESTRATEGIA_RND = 4     # Random
ESTRATEGIA_GRIM = 5    # Rancoroso (Grim Trigger)

NOMES_ESTRATEGIAS = ['C', 'D', 'TFT', 'TF2T', 'RND', 'GRIM']

# Cores RGB para o Pygame
COR_FUNDO = (15, 23, 42)
CORES_PYGAME = {
    ESTRATEGIA_C: (34, 197, 94),     # Verde
    ESTRATEGIA_D: (239, 68, 68),    # Vermelho
    ESTRATEGIA_TFT: (234, 179, 8),   # Amarelo
    ESTRATEGIA_TF2T: (249, 115, 22), # Laranja
    ESTRATEGIA_RND: (168, 85, 247),  # Roxo
    ESTRATEGIA_GRIM: (6, 182, 212)   # Ciano
}

# Cores HEX para os gráficos do Matplotlib (padrão publicação)
CORES_HEX = ['#22c55e', '#ef4444', '#eab308', '#f97316', '#a855f7', '#06b6d4']

# Parâmetros de Axelrod {R, S, T, P}
R = 3.0
S = 0.0
T = 5.0
P = 1.0

TAXA_ERRO = 0.05 # Erro de execução (e) inicial

# ==========================================
# 2. REGRAS DA SIMULAÇÃO (SUA IMPLEMENTAÇÃO)
# ==========================================
def idx(d):
    return d + 1

def decidir_acao_com_erro(acao_pretendida, e):
    if np.random.rand() < e:
        return 1 - acao_pretendida
    return acao_pretendida

def obter_acoes_executadas(grade_estrategias, acoes_t1, acoes_t2, e, turno_1=False):
    acoes = np.zeros((LARGURA_GRADE, ALTURA_GRADE, 3, 3), dtype=int)
    
    for x in range(LARGURA_GRADE):
        for y in range(ALTURA_GRADE):
            est = grade_estrategias[x, y]
            
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    
                    vx = (x + dx) % LARGURA_GRADE
                    vy = (y + dy) % ALTURA_GRADE
                    
                    # Memória de ações do vizinho contra esta célula específica
                    acao_vizinho_t1 = acoes_t1[vx, vy, idx(-dx), idx(-dy)]
                    acao_vizinho_t2 = acoes_t2[vx, vy, idx(-dx), idx(-dy)]
                    
                    if est == ESTRATEGIA_C:
                        pretendida = 1
                    elif est == ESTRATEGIA_D:
                        pretendida = 0
                    elif est == ESTRATEGIA_RND:
                        pretendida = np.random.choice([0, 1])
                    elif est in [ESTRATEGIA_TFT, ESTRATEGIA_TF2T, ESTRATEGIA_GRIM]:
                        if turno_1:
                            pretendida = 1  # Resposta inicial no Turno 1
                        else:
                            if est == ESTRATEGIA_TFT:
                                pretendida = acao_vizinho_t1
                            elif est == ESTRATEGIA_TF2T:
                                if acao_vizinho_t1 == 0 and acao_vizinho_t2 == 0:
                                    pretendida = 0
                                else:
                                    pretendida = 1
                            elif est == ESTRATEGIA_GRIM:
                                if acao_vizinho_t1 == 0 or acao_vizinho_t2 == 0:
                                    pretendida = 0
                                else:
                                    pretendida = 1
                    
                    acoes[x, y, idx(dx), idx(dy)] = decidir_acao_com_erro(pretendida, e)
                    
    return acoes

def calcular_payoffs(acoes):
    payoffs = np.zeros((LARGURA_GRADE, ALTURA_GRADE), dtype=float)
    
    for x in range(LARGURA_GRADE):
        for y in range(ALTURA_GRADE):
            total_payoff = 0.0
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0: continue
                    vx = (x + dx) % LARGURA_GRADE
                    vy = (y + dy) % ALTURA_GRADE
                    
                    minha_acao = acoes[x, y, idx(dx), idx(dy)]
                    acao_dele = acoes[vx, vy, idx(-dx), idx(-dy)]
                    
                    if minha_acao == 1 and acao_dele == 1: total_payoff += R
                    elif minha_acao == 1 and acao_dele == 0: total_payoff += S
                    elif minha_acao == 0 and acao_dele == 1: total_payoff += T
                    elif minha_acao == 0 and acao_dele == 0: total_payoff += P
                        
            payoffs[x, y] = total_payoff
    return payoffs

def atualizar_estrategias_e_historico(grade_estrategias, acoes_t1, acoes_t2, payoffs):
    nova_grade = grade_estrategias.copy()
    novas_acoes_t1 = acoes_t1.copy()
    novas_acoes_t2 = acoes_t2.copy()
    
    for x in range(LARGURA_GRADE):
        for y in range(ALTURA_GRADE):
            meu_payoff = payoffs[x, y]
            melhor_payoff = meu_payoff
            melhor_pos = (x, y)
            
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0: continue
                    
                    vx = (x + dx) % LARGURA_GRADE
                    vy = (y + dy) % ALTURA_GRADE
                    payoff_vizinho = payoffs[vx, vy]
                    
                    if payoff_vizinho > melhor_payoff:
                        melhor_payoff = payoff_vizinho
                        melhor_pos = (vx, vy)
            
            bx, by = melhor_pos
            # Herança do melhor vizinho (Estratégia + Histórico)
            if melhor_pos != (x, y):
                nova_grade[x, y] = grade_estrategias[bx, by]
                novas_acoes_t1[x, y] = acoes_t1[bx, by]
                novas_acoes_t2[x, y] = acoes_t2[bx, by]
                
    return nova_grade, novas_acoes_t1, novas_acoes_t2

# ==========================================
# 3. GERADOR DE FIGURAS PARA O ARTIGO
# ==========================================
def exportar_figura_artigo(historico_densidades, grade_atual, e, geracao_atual):
    """Gera e salva a figura no padrão Nature/Scientific Reports."""
    densidades = np.array(historico_densidades)
    geracoes = np.arange(len(densidades))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [1.3, 1]})
    
    # (a) Linhas temporais
    for i, nome_strat in enumerate(NOMES_ESTRATEGIAS):
        lw = 3.0 if nome_strat == 'TF2T' else 1.8
        ax1.plot(geracoes, densidades[:, i], label=nome_strat, color=CORES_HEX[i], linewidth=lw)
        
    ax1.set_title('(a) Population Dynamics', fontweight='bold', loc='left')
    ax1.set_xlabel('Generation (t)')
    ax1.set_ylabel('Population Fraction')
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc='center right', frameon=True, facecolor='white', framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # (b) Snapshot da grade
    cmap_custom = ListedColormap(CORES_HEX)
    ax2.imshow(grade_atual.T, cmap=cmap_custom, vmin=0, vmax=5)
    ax2.set_title(f'(b) Spatial Snapshot (t = {geracao_atual})', fontweight='bold', loc='left')
    ax2.axis('off')

    taxa_pct = int(round(e * 100))
    nome_arquivo = f"Figura_Real_e{taxa_pct}_t{geracao_atual}.png"
    plt.suptitle(f"Figure: Spatial Game Dynamics under Execution Noise (e = {taxa_pct}%)", y=0.98, fontsize=13)
    plt.tight_layout()
    plt.savefig(nome_arquivo, dpi=300)
    plt.close()
    print(f"\n[SUCESSO] Figura exportada em 300 DPI: {nome_arquivo}")

# ==========================================
# 4. LOOP PRINCIPAL
# ==========================================
def main():
    global TAXA_ERRO
    pygame.init()
    fonte = pygame.font.SysFont("Arial", 15, "bold")
    tela = pygame.display.set_mode((LARGURA, ALTURA))
    pygame.display.set_caption("Dilema Espacial - Simulação Real & Exportador de Figuras")
    relogio = pygame.time.Clock()

    np.random.seed(42)
    grade_estrategias = np.random.choice([0, 1, 2, 3, 4, 5], size=(LARGURA_GRADE, ALTURA_GRADE))
    acoes_t1 = np.ones((LARGURA_GRADE, ALTURA_GRADE, 3, 3), dtype=int)
    acoes_t2 = np.ones((LARGURA_GRADE, ALTURA_GRADE, 3, 3), dtype=int)
    
    historico_densidades = []
    geracao = 0
    em_pausa = True
    primeiro_turno = True
    rodando = True

    while rodando:
        tela.fill(COR_FUNDO)

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                rodando = False
            elif evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_SPACE:
                    em_pausa = not em_pausa
                elif evento.key == pygame.K_r:
                    np.random.seed(42)
                    grade_estrategias = np.random.choice([0, 1, 2, 3, 4, 5], size=(LARGURA_GRADE, ALTURA_GRADE))
                    acoes_t1.fill(1)
                    acoes_t2.fill(1)
                    historico_densidades = []
                    geracao = 0
                    primeiro_turno = True
                elif evento.key == pygame.K_e:
                    TAXA_ERRO = min(0.5, round(TAXA_ERRO + 0.01, 2))
                elif evento.key == pygame.K_d:
                    TAXA_ERRO = max(0.0, round(TAXA_ERRO - 0.01, 2))
                elif evento.key == pygame.K_s:
                    # Tecla S: Salva a figura com os dados acumulados
                    if len(historico_densidades) > 0:
                        exportar_figura_artigo(historico_densidades, grade_estrategias, TAXA_ERRO, geracao)

        # Atualização do modelo
        if not em_pausa:
            # Registra proporção atual das populações
            contagem = np.bincount(grade_estrategias.flatten(), minlength=6)
            total_celulas = LARGURA_GRADE * ALTURA_GRADE
            historico_densidades.append(contagem / total_celulas)

            acoes_atuais = obter_acoes_executadas(grade_estrategias, acoes_t1, acoes_t2, TAXA_ERRO, primeiro_turno)
            payoffs = calcular_payoffs(acoes_atuais)
            grade_estrategias, acoes_t1, acoes_t2 = atualizar_estrategias_e_historico(
                grade_estrategias, acoes_atuais, acoes_t1, payoffs
            )
            primeiro_turno = False
            geracao += 1

        # Renderização do Grid
        for x in range(LARGURA_GRADE):
            for y in range(ALTURA_GRADE):
                rect = pygame.Rect(x * TAMANHO_CELULA, y * TAMANHO_CELULA, TAMANHO_CELULA - 1, TAMANHO_CELULA - 1)
                pygame.draw.rect(tela, CORES_PYGAME[grade_estrategias[x, y]], rect)

        # HUD / Painel Informativo
        status_txt = "PAUSADO" if em_pausa else "RODANDO"
        hud_linhas = [
            f"Geração: {geracao} | Status: {status_txt}",
            f"Taxa de Erro (e): {TAXA_ERRO*100:.1f}%  [Teclas E / D para alterar]",
            "Controles: [ESPAÇO] Pausar/Rodar | [R] Reiniciar | [S] Salvar Figura HD",
            "----------------------------------------------------------------------"
        ]
        
        # Adiciona porcentagens populacionais em tempo real na tela
        contagem = np.bincount(grade_estrategias.flatten(), minlength=6)
        total_c = LARGURA_GRADE * ALTURA_GRADE
        for i, nome in enumerate(NOMES_ESTRATEGIAS):
            pct = (contagem[i] / total_c) * 100
            hud_linhas.append(f"{nome}: {pct:.1f}%")

        y_offset = 10
        for linha in hud_linhas:
            surf_texto = fonte.render(linha, True, (255, 255, 255))
            # Sombra para facilitar leitura sobre o grid
            surf_sombra = fonte.render(linha, True, (0, 0, 0))
            tela.blit(surf_sombra, (11, y_offset + 1))
            tela.blit(surf_texto, (10, y_offset))
            y_offset += 20

        pygame.display.flip()
        relogio.tick(30)

    pygame.quit()

if __name__ == "__main__":
    main()