import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Carregar os dados
df_peso = pd.read_excel('dados_limpos_divididos_peso_feto.xlsx')
df_sem_peso = pd.read_excel('dados_limpos_divididos_sem_peso_imputados.xlsx')

print("Dados carregados com sucesso!")
print(f"\nShape do arquivo com peso fetal: {df_peso.shape}")
print(f"Shape do arquivo sem peso fetal: {df_sem_peso.shape}")
print(f"\nColunas do arquivo com peso fetal: {list(df_peso.columns)}")
print(f"\nColunas do arquivo sem peso fetal: {list(df_sem_peso.columns)}")

# ============================================
# PARTE 1: PAIRPLOT - 14 VARIÁVEIS (COM PESO FETAL)
# ============================================
print("\n" + "="*70)
print("CRIANDO PAIRPLOT PARA 14 VARIÁVEIS (COM PESO FETAL)...")
print("="*70)

# Selecionar as 14 variáveis
cols_peso = df_peso.columns.tolist()

# Criar pairplot
fig1 = plt.figure(figsize=(20, 20))
pairplot_peso = sns.pairplot(df_peso[cols_peso], 
                             diag_kind='hist',
                             plot_kws={'alpha': 0.6, 's': 30, 'edgecolor': 'k'},
                             diag_kws={'bins': 30, 'edgecolor': 'black'})
pairplot_peso.fig.suptitle('Pairplot - 14 Variáveis (Incluindo Peso Fetal)', 
                           y=1.02, fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('pairplot_14_variaveis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Pairplot das 14 variáveis salvo como 'pairplot_14_variaveis.png'")

# ============================================
# PARTE 2: PAIRPLOT - 13 VARIÁVEIS (SEM PESO FETAL)
# ============================================
print("\n" + "="*70)
print("CRIANDO PAIRPLOT PARA 13 VARIÁVEIS (SEM PESO FETAL)...")
print("="*70)

# Selecionar as 13 variáveis
cols_sem_peso = df_sem_peso.columns.tolist()

# Criar pairplot
fig2 = plt.figure(figsize=(18, 18))
pairplot_sem_peso = sns.pairplot(df_sem_peso[cols_sem_peso], 
                                  diag_kind='hist',
                                  plot_kws={'alpha': 0.6, 's': 30, 'edgecolor': 'k'},
                                  diag_kws={'bins': 30, 'edgecolor': 'black'})
pairplot_sem_peso.fig.suptitle('Pairplot - 13 Variáveis (Sem Peso Fetal)', 
                                y=1.02, fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('pairplot_13_variaveis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Pairplot das 13 variáveis salvo como 'pairplot_13_variaveis.png'")

# ============================================
# PARTE 3: MAPAS DE CALOR DE CORRELAÇÕES
# ============================================
print("\n" + "="*70)
print("CALCULANDO E CRIANDO MAPAS DE CALOR DE CORRELAÇÕES...")
print("="*70)

def calcular_xi_correlation(df):
    """
    Calcula a correlação Xi (ξ) baseada em copulas
    """
    n = df.shape[0]
    p = df.shape[1]
    xi_matrix = np.zeros((p, p))
    
    for i in range(p):
        for j in range(p):
            if i == j:
                xi_matrix[i, j] = 1.0
            else:
                # Converter para ranks normalizados
                ranks_i = stats.rankdata(df.iloc[:, i]) / (n + 1)
                ranks_j = stats.rankdata(df.iloc[:, j]) / (n + 1)
                
                # Calcular copula empírica
                n_ij = np.sum((ranks_i <= ranks_i) & (ranks_j <= ranks_j))
                xi = (n_ij - n/4) / (n * np.log(2))
                xi_matrix[i, j] = xi
    
    return pd.DataFrame(xi_matrix, index=df.columns, columns=df.columns)

# Criar mapa de calor para 14 variáveis
print("\n--- MAPAS DE CALOR - 14 VARIÁVEIS ---")

# Pearson
pearson_14 = df_peso[cols_peso].corr(method='pearson')

# Kendall
kendall_14 = df_peso[cols_peso].corr(method='kendall')

# Spearman
spearman_14 = df_peso[cols_peso].corr(method='spearman')

# Xi (ξ)
xi_14 = calcular_xi_correlation(df_peso[cols_peso])

# Criar figura com 4 subplots
fig3, axes = plt.subplots(2, 2, figsize=(20, 18))
fig3.suptitle('Mapas de Calor de Correlações - 14 Variáveis', 
              fontsize=18, fontweight='bold', y=0.995)

# Pearson
sns.heatmap(pearson_14, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Pearson'},
            annot_kws={'size': 7}, ax=axes[0, 0])
axes[0, 0].set_title('Correlação de Pearson', fontsize=14, fontweight='bold')
axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[0, 0].set_yticklabels(axes[0, 0].get_yticklabels(), rotation=0, fontsize=8)

# Kendall
sns.heatmap(kendall_14, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Kendall'},
            annot_kws={'size': 7}, ax=axes[0, 1])
axes[0, 1].set_title('Correlação de Kendall', fontsize=14, fontweight='bold')
axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[0, 1].set_yticklabels(axes[0, 1].get_yticklabels(), rotation=0, fontsize=8)

# Spearman
sns.heatmap(spearman_14, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Spearman'},
            annot_kws={'size': 7}, ax=axes[1, 0])
axes[1, 0].set_title('Correlação de Spearman', fontsize=14, fontweight='bold')
axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[1, 0].set_yticklabels(axes[1, 0].get_yticklabels(), rotation=0, fontsize=8)

# Xi (ξ)
sns.heatmap(xi_14, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'ξ (Xi)'},
            annot_kws={'size': 7}, ax=axes[1, 1])
axes[1, 1].set_title('Correlação ξ (Xi)', fontsize=14, fontweight='bold')
axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45, ha='right', fontsize=8)
axes[1, 1].set_yticklabels(axes[1, 1].get_yticklabels(), rotation=0, fontsize=8)

plt.tight_layout()
plt.savefig('heatmap_correlacoes_14_variaveis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Mapas de calor para 14 variáveis salvos como 'heatmap_correlacoes_14_variaveis.png'")

# Criar mapa de calor para 13 variáveis
print("\n--- MAPAS DE CALOR - 13 VARIÁVEIS ---")

# Pearson
pearson_13 = df_sem_peso[cols_sem_peso].corr(method='pearson')

# Kendall
kendall_13 = df_sem_peso[cols_sem_peso].corr(method='kendall')

# Spearman
spearman_13 = df_sem_peso[cols_sem_peso].corr(method='spearman')

# Xi (ξ)
xi_13 = calcular_xi_correlation(df_sem_peso[cols_sem_peso])

# Criar figura com 4 subplots
fig4, axes = plt.subplots(2, 2, figsize=(18, 16))
fig4.suptitle('Mapas de Calor de Correlações - 13 Variáveis', 
              fontsize=18, fontweight='bold', y=0.995)

# Pearson
sns.heatmap(pearson_13, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Pearson'},
            annot_kws={'size': 8}, ax=axes[0, 0])
axes[0, 0].set_title('Correlação de Pearson', fontsize=14, fontweight='bold')
axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45, ha='right', fontsize=9)
axes[0, 0].set_yticklabels(axes[0, 0].get_yticklabels(), rotation=0, fontsize=9)

# Kendall
sns.heatmap(kendall_13, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Kendall'},
            annot_kws={'size': 8}, ax=axes[0, 1])
axes[0, 1].set_title('Correlação de Kendall', fontsize=14, fontweight='bold')
axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45, ha='right', fontsize=9)
axes[0, 1].set_yticklabels(axes[0, 1].get_yticklabels(), rotation=0, fontsize=9)

# Spearman
sns.heatmap(spearman_13, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'Spearman'},
            annot_kws={'size': 8}, ax=axes[1, 0])
axes[1, 0].set_title('Correlação de Spearman', fontsize=14, fontweight='bold')
axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45, ha='right', fontsize=9)
axes[1, 0].set_yticklabels(axes[1, 0].get_yticklabels(), rotation=0, fontsize=9)

# Xi (ξ)
sns.heatmap(xi_13, annot=True, fmt='.3f', cmap='RdBu_r', 
            center=0, square=True, cbar_kws={'label': 'ξ (Xi)'},
            annot_kws={'size': 8}, ax=axes[1, 1])
axes[1, 1].set_title('Correlação ξ (Xi)', fontsize=14, fontweight='bold')
axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45, ha='right', fontsize=9)
axes[1, 1].set_yticklabels(axes[1, 1].get_yticklabels(), rotation=0, fontsize=9)

plt.tight_layout()
plt.savefig('heatmap_correlacoes_13_variaveis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Mapas de calor para 13 variáveis salvos como 'heatmap_correlacoes_13_variaveis.png'")

# Salvar dados de correlação em arquivos CSV
print("\n" + "="*70)
print("SALVANDO DADOS DE CORRELAÇÃO EM ARQUIVOS CSV...")
print("="*70)

pearson_14.to_csv('correlacao_pearson_14.csv', index=True, float_format='%.4f')
kendall_14.to_csv('correlacao_kendall_14.csv', index=True, float_format='%.4f')
spearman_14.to_csv('correlacao_spearman_14.csv', index=True, float_format='%.4f')
xi_14.to_csv('correlacao_xi_14.csv', index=True, float_format='%.4f')

pearson_13.to_csv('correlacao_pearson_13.csv', index=True, float_format='%.4f')
kendall_13.to_csv('correlacao_kendall_13.csv', index=True, float_format='%.4f')
spearman_13.to_csv('correlacao_spearman_13.csv', index=True, float_format='%.4f')
xi_13.to_csv('correlacao_xi_13.csv', index=True, float_format='%.4f')

print("✓ Arquivos CSV de correlação salvos com sucesso!")

# ============================================
# RESUMO ESTATÍSTICO
# ============================================
print("\n" + "="*70)
print("RESUMO DA ANÁLISE")
print("="*70)
print(f"\nTotal de observações (14 variáveis): {len(df_peso)}")
print(f"Total de observações (13 variáveis): {len(df_sem_peso)}")

print("\n\n=== ANÁLISE CONCLUÍDA COM SUCESSO! ===")
print("\nArquivos gerados:")
print("1. pairplot_14_variaveis.png - Pairplot com 14 variáveis")
print("2. pairplot_13_variaveis.png - Pairplot com 13 variáveis")
print("3. heatmap_correlacoes_14_variaveis.png - Correlações (Pearson, Kendall, Spearman, ξ) - 14 variáveis")
print("4. heatmap_correlacoes_13_variaveis.png - Correlações (Pearson, Kendall, Spearman, ξ) - 13 variáveis")
print("\nArquivos CSV gerados:")
print("5. correlacao_pearson_14.csv")
print("6. correlacao_kendall_14.csv")
print("7. correlacao_spearman_14.csv")
print("8. correlacao_xi_14.csv")
print("9. correlacao_pearson_13.csv")
print("10. correlacao_kendall_13.csv")
print("11. correlacao_spearman_13.csv")
print("12. correlacao_xi_13.csv")