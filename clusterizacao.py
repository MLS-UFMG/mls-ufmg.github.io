import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("CLUSTERIZAÇÃO - APRENDIZADO DE MÁQUINA NÃO SUPERVISIONADO")
print("="*80)

# Carregar os dados
df_peso = pd.read_excel('dados_limpos_divididos_peso_feto.xlsx')
df_sem_peso = pd.read_excel('dados_limpos_divididos_sem_peso_imputados.xlsx')

print("\n📊 Dados carregados:")
print(f"  - Dataset com peso fetal: {df_peso.shape} (14 variáveis)")
print(f"  - Dataset sem peso fetal: {df_sem_peso.shape} (13 variáveis)")

# ============================================
# FUNÇÕES DE CLUSTERIZAÇÃO
# ============================================

def preparar_dados(df, nome_dataset):
    """Prepara os dados para clusterização"""
    print(f"\n{'='*70}")
    print(f"PREPARANDO DADOS: {nome_dataset}")
    print(f"{'='*70}")
    
    # Remover valores nulos
    df_clean = df.dropna()
    print(f"  - Observações após limpeza: {len(df_clean)}")
    
    # Normalizar os dados
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean)
    
    # Aplicar PCA para visualização
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"  - Variância explicada pelo PCA: {pca.explained_variance_ratio_.sum():.2%}")
    print(f"    PC1: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"    PC2: {pca.explained_variance_ratio_[1]:.2%}")
    
    return X_scaled, X_pca, df_clean, scaler, pca

def encontrar_numero_clusters_otimo(X, max_clusters=10):
    """Encontra o número ótimo de clusters usando Elbow Method e Silhouette"""
    print("\n  🔍 Encontrando número ótimo de clusters...")
    
    # Elbow Method
    inertias = []
    silhouette_scores = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        
        if len(set(kmeans.labels_)) > 1:
            score = silhouette_score(X, kmeans.labels_)
            silhouette_scores.append(score)
        else:
            silhouette_scores.append(0)
    
    # Encontrar o cotovelo (ponto de maior curvatura)
    deltas = np.diff(inertias)
    double_deltas = np.diff(deltas)
    elbow_k = np.argmax(double_deltas) + 3
    
    # Encontrar melhor silhouette
    best_silhouette_k = np.argmax(silhouette_scores) + 2
    
    print(f"    - Elbow Method sugere: {elbow_k} clusters")
    print(f"    - Silhouette Score sugere: {best_silhouette_k} clusters")
    
    return elbow_k, best_silhouette_k, K_range, inertias, silhouette_scores

def plot_elbow_method(K_range, inertias, silhouette_scores, titulo):
    """Plota o gráfico do Elbow Method e Silhouette Score"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Elbow Plot
    ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Número de Clusters', fontsize=12)
    ax1.set_ylabel('Inércia (Within-Cluster Sum of Squares)', fontsize=12)
    ax1.set_title(f'{titulo} - Elbow Method', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=np.argmax(np.diff(np.diff(inertias))) + 3, 
                color='r', linestyle='--', linewidth=2, label='Ponto de Cotovelo')
    ax1.legend()
    
    # Silhouette Plot
    ax2.plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Número de Clusters', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title(f'{titulo} - Silhouette Score', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=np.argmax(silhouette_scores) + 2, 
                color='r', linestyle='--', linewidth=2, label='Máximo Silhouette')
    ax2.legend()
    
    plt.tight_layout()
    return fig

def executar_kmeans(X, n_clusters):
    """Executa K-Means clustering"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_
    
    # Métricas
    sil_score = silhouette_score(X, labels) if len(set(labels)) > 1 else 0
    ch_score = calinski_harabasz_score(X, labels) if len(set(labels)) > 1 else 0
    db_score = davies_bouldin_score(X, labels) if len(set(labels)) > 1 else 0
    
    return labels, centroids, {'silhouette': sil_score, 'calinski': ch_score, 'davies': db_score}

def executar_hierarchical(X, n_clusters):
    """Executa Hierarchical Clustering"""
    hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
    labels = hierarchical.fit_predict(X)
    
    # Métricas
    sil_score = silhouette_score(X, labels) if len(set(labels)) > 1 else 0
    ch_score = calinski_harabasz_score(X, labels) if len(set(labels)) > 1 else 0
    db_score = davies_bouldin_score(X, labels) if len(set(labels)) > 1 else 0
    
    return labels, {'silhouette': sil_score, 'calinski': ch_score, 'davies': db_score}

def executar_gmm(X, n_clusters):
    """Executa Gaussian Mixture Models"""
    gmm = GaussianMixture(n_components=n_clusters, random_state=42)
    labels = gmm.fit_predict(X)
    
    # Métricas
    sil_score = silhouette_score(X, labels) if len(set(labels)) > 1 else 0
    ch_score = calinski_harabasz_score(X, labels) if len(set(labels)) > 1 else 0
    db_score = davies_bouldin_score(X, labels) if len(set(labels)) > 1 else 0
    
    return labels, gmm, {'silhouette': sil_score, 'calinski': ch_score, 'davies': db_score}

def executar_dbscan(X, eps=0.5, min_samples=5):
    """Executa DBSCAN clustering"""
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    # Métricas
    if len(set(labels)) > 1:
        sil_score = silhouette_score(X, labels)
        ch_score = calinski_harabasz_score(X, labels)
        db_score = davies_bouldin_score(X, labels)
    else:
        sil_score = ch_score = db_score = 0
    
    return labels, {'n_clusters': n_clusters, 'n_noise': n_noise, 
                   'silhouette': sil_score, 'calinski': ch_score, 'davies': db_score}

def plot_clusters(X_pca, labels, titulo, metodo):
    """Plota os clusters usando PCA"""
    plt.figure(figsize=(12, 8))
    
    unique_labels = set(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors):
        if label == -1:
            # Noise points para DBSCAN
            marker = 'x'
            label_name = 'Noise'
            alpha = 0.3
        else:
            marker = 'o'
            label_name = f'Cluster {label}'
            alpha = 0.6
        
        mask = (labels == label)
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                   c=[color], marker=marker, s=100, 
                   alpha=alpha, label=label_name, edgecolors='black', linewidth=0.5)
    
    plt.xlabel(f'PC1 ({titulo.split(" - ")[0]})', fontsize=12)
    plt.ylabel(f'PC2 ({titulo.split(" - ")[0]})', fontsize=12)
    plt.title(f'{titulo}\n{metodo}', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt.gcf()

def plot_dendrograma(X, max_d=None, titulo="Dendrograma"):
    """Plota o dendrograma para hierarchical clustering"""
    plt.figure(figsize=(15, 8))
    
    linkage_matrix = linkage(X, method='ward')
    
    dendrogram(linkage_matrix,
               truncate_mode='lastp',
               p=30,
               show_leaf_counts=True,
               leaf_rotation=90.,
               leaf_font_size=12.,
               show_contracted=True)
    
    if max_d:
        plt.axhline(y=max_d, c='k', linestyle='--', linewidth=2)
    
    plt.xlabel('Amostras (ou Grupos de Amostras)', fontsize=12)
    plt.ylabel('Distância', fontsize=12)
    plt.title(titulo, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return plt.gcf()

def analisar_clusters(df, labels, metodo):
    """Analisa as características de cada cluster"""
    df_copy = df.copy()
    df_copy['Cluster'] = labels
    
    print(f"\n  📈 Análise dos Clusters - {metodo}:")
    print(f"  {'='*70}")
    
    # Contagem por cluster
    cluster_counts = df_copy['Cluster'].value_counts().sort_index()
    print(f"\n  Distribuição por cluster:")
    for cluster, count in cluster_counts.items():
        print(f"    Cluster {cluster}: {count} observações ({count/len(df_copy)*100:.1f}%)")
    
    # Estatísticas por cluster
    print(f"\n  Estatísticas por cluster:")
    cluster_stats = df_copy.groupby('Cluster').agg(['mean', 'std'])
    print(cluster_stats.to_string())
    
    return df_copy

def criar_resumo_clusters(metodos, metricas_dict):
    """Cria um resumo comparativo dos métodos"""
    resumo = []
    
    for metodo in metodos:
        metricas = metricas_dict[metodo]
        resumo.append({
            'Método': metodo,
            'Silhouette Score': metricas['silhouette'],
            'Calinski-Harabasz': metricas['calinski'],
            'Davies-Bouldin': metricas['davies'],
            'Nº Clusters': metricas.get('n_clusters', len(set(metricas.get('labels', []))))
        })
    
    return pd.DataFrame(resumo)

# ============================================
# ANÁLISE PRINCIPAL
# ============================================

datasets = [
    (df_peso, "14 Variáveis (Com Peso Fetal)"),
    (df_sem_peso, "13 Variáveis (Sem Peso Fetal)")
]

all_results = {}

for df, nome in datasets:
    print(f"\n\n{'#'*80}")
    print(f"# ANÁLISE DE CLUSTERIZAÇÃO: {nome}")
    print(f"{'#'*80}")
    
    # Preparar dados
    X_scaled, X_pca, df_clean, scaler, pca = preparar_dados(df, nome)
    
    # Encontrar número ótimo de clusters
    elbow_k, silhouette_k, K_range, inertias, silhouette_scores = encontrar_numero_clusters_otimo(X_scaled)
    
    # Plotar Elbow Method
    fig_elbow = plot_elbow_method(K_range, inertias, silhouette_scores, nome)
    fig_elbow.savefig(f'elbow_method_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                      dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Elbow Method salvo")
    
    # Usar silhouette_k como número de clusters (geralmente melhor)
    n_clusters = silhouette_k
    print(f"\n  📊 Usando {n_clusters} clusters para análise")
    
    # Executar diferentes algoritmos de clusterização
    resultados = {}
    
    # 1. K-Means
    print(f"\n  1️⃣  K-Means Clustering...")
    labels_kmeans, centroids_kmeans, metricas_kmeans = executar_kmeans(X_scaled, n_clusters)
    resultados['K-Means'] = {'labels': labels_kmeans, 'metricas': metricas_kmeans}
    
    fig_kmeans = plot_clusters(X_pca, labels_kmeans, nome, "K-Means")
    fig_kmeans.savefig(f'clusters_kmeans_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                       dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ K-Means concluído - Silhouette: {metricas_kmeans['silhouette']:.4f}")
    
    # 2. Hierarchical Clustering
    print(f"\n  2️⃣  Hierarchical Clustering...")
    labels_hier, metricas_hier = executar_hierarchical(X_scaled, n_clusters)
    resultados['Hierarchical'] = {'labels': labels_hier, 'metricas': metricas_hier}
    
    fig_hier = plot_clusters(X_pca, labels_hier, nome, "Hierarchical Clustering")
    fig_hier.savefig(f'clusters_hierarchical_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                     dpi=150, bbox_inches='tight')
    plt.close()
    
    # Dendrograma
    fig_dendro = plot_dendrograma(X_scaled, titulo=f"Dendrograma - {nome}")
    fig_dendro.savefig(f'dendrograma_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                       dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Hierarchical concluído - Silhouette: {metricas_hier['silhouette']:.4f}")
    
    # 3. Gaussian Mixture Models
    print(f"\n  3️⃣  Gaussian Mixture Models (GMM)...")
    labels_gmm, gmm_model, metricas_gmm = executar_gmm(X_scaled, n_clusters)
    resultados['GMM'] = {'labels': labels_gmm, 'metricas': metricas_gmm, 'model': gmm_model}
    
    fig_gmm = plot_clusters(X_pca, labels_gmm, nome, "Gaussian Mixture Models")
    fig_gmm.savefig(f'clusters_gmm_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                    dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ GMM concluído - Silhouette: {metricas_gmm['silhouette']:.4f}")
    
    # 4. DBSCAN
    print(f"\n  4️⃣  DBSCAN Clustering...")
    labels_dbscan, metricas_dbscan = executar_dbscan(X_scaled, eps=0.5, min_samples=5)
    resultados['DBSCAN'] = {'labels': labels_dbscan, 'metricas': metricas_dbscan}
    
    fig_dbscan = plot_clusters(X_pca, labels_dbscan, nome, f"DBSCAN ({metricas_dbscan['n_clusters']} clusters)")
    fig_dbscan.savefig(f'clusters_dbscan_{nome.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")}.png', 
                       dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ DBSCAN concluído - {metricas_dbscan['n_clusters']} clusters, {metricas_dbscan['n_noise']} noise points")
    
    # Analisar clusters do melhor método (baseado no silhouette score)
    metodos_com_metricas = ['K-Means', 'Hierarchical', 'GMM']
    melhor_metodo = max(metodos_com_metricas, 
                       key=lambda x: resultados[x]['metricas']['silhouette'])
    
    print(f"\n  🏆 Melhor método: {melhor_metodo} (Silhouette: {resultados[melhor_metodo]['metricas']['silhouette']:.4f})")
    
    # Analisar detalhadamente os clusters do melhor método
    df_clusterizado = analisar_clusters(df_clean, resultados[melhor_metodo]['labels'], melhor_metodo)
    
    # Criar comparação de métricas
    print(f"\n  📊 Comparação de Métricas:")
    metricas_comp = {
        'K-Means': resultados['K-Means']['metricas'],
        'Hierarchical': resultados['Hierarchical']['metricas'],
        'GMM': resultados['GMM']['metricas'],
        'DBSCAN': resultados['DBSCAN']['metricas']
    }
    
    for metodo, metricas in metricas_comp.items():
        print(f"    {metodo}:")
        print(f"      Silhouette: {metricas['silhouette']:.4f}")
        print(f"      Calinski-Harabasz: {metricas['calinski']:.2f}")
        print(f"      Davies-Bouldin: {metricas['davies']:.4f}")
    
    # Salvar resultados
    all_results[nome] = {
        'X_scaled': X_scaled,
        'X_pca': X_pca,
        'df_clean': df_clean,
        'n_clusters': n_clusters,
        'resultados': resultados,
        'melhor_metodo': melhor_metodo,
        'metricas_comp': metricas_comp
    }

# ============================================
# CRIAR VISUALIZAÇÕES COMPARATIVAS
# ============================================

print(f"\n\n{'#'*80}")
print(f"# CRIANDO VISUALIZAÇÕES COMPARATIVAS")
print(f"{'#'*80}")

# Comparação de Silhouette Scores entre datasets e métodos
fig_comp, axes = plt.subplots(2, 2, figsize=(16, 12))
fig_comp.suptitle('Comparação de Métodos de Clusterização - Silhouette Score', 
                  fontsize=16, fontweight='bold')

datasets_nomes = list(all_results.keys())
metodos = ['K-Means', 'Hierarchical', 'GMM', 'DBSCAN']

for idx, dataset in enumerate(datasets_nomes):
    row = idx // 2
    col = idx % 2
    
    ax = axes[row, col]
    
    silhouette_values = []
    for metodo in metodos:
        silhouette_values.append(all_results[dataset]['resultados'][metodo]['metricas']['silhouette'])
    
    bars = ax.bar(metodos, silhouette_values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    ax.set_ylabel('Silhouette Score', fontsize=11)
    ax.set_title(dataset, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    # Adicionar valores nas barras
    for bar, value in zip(bars, silhouette_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    # Rotacionar labels x
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('comparacao_silhouette_scores.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Gráfico comparativo salvo")

# ============================================
# SALVAR RESULTADOS EM ARQUIVOS
# ============================================

print(f"\n\n{'#'*80}")
print(f"# SALVANDO RESULTADOS")
print(f"{'#'*80}")

for dataset in datasets_nomes:
    dataset_nome_arquivo = dataset.replace(" ", "_").replace("(", "").replace(")", "").replace("é", "e")
    
    # Adicionar labels ao dataframe para cada método
    df_resultados = all_results[dataset]['df_clean'].copy()
    
    for metodo in metodos:
        labels = all_results[dataset]['resultados'][metodo]['labels']
        df_resultados[f'Cluster_{metodo.replace(" ", "_")}'] = labels
    
    df_resultados.to_excel(f'clusters_resultados_{dataset_nome_arquivo}.xlsx', index=False)
    print(f"  ✓ Resultados salvos: clusters_resultados_{dataset_nome_arquivo}.xlsx")

# Criar resumo geral
resumo_geral = []
for dataset in datasets_nomes:
    for metodo in metodos:
        metricas = all_results[dataset]['resultados'][metodo]['metricas']
        n_clusters = metricas.get('n_clusters', len(set(all_results[dataset]['resultados'][metodo]['labels'])))
        resumo_geral.append({
            'Dataset': dataset,
            'Método': metodo,
            'Nº Clusters': n_clusters,
            'Silhouette Score': metricas['silhouette'],
            'Calinski-Harabasz': metricas['calinski'],
            'Davies-Bouldin': metricas['davies']
        })

df_resumo_geral = pd.DataFrame(resumo_geral)
df_resumo_geral.to_excel('resumo_geral_clusterizacao.xlsx', index=False)
print(f"  ✓ Resumo geral salvo: resumo_geral_clusterizacao.xlsx")

print(f"\n\n{'='*80}")
print(f"✅ ANÁLISE DE CLUSTERIZAÇÃO CONCLUÍDA COM SUCESSO!")
print(f"{'='*80}")
print(f"\n📁 Arquivos gerados:")
print(f"  1. elbow_method_*.png - Gráficos do Elbow Method")
print(f"  2. clusters_kmeans_*.png - Visualização dos clusters K-Means")
print(f"  3. clusters_hierarchical_*.png - Visualização dos clusters Hierarchical")
print(f"  4. clusters_gmm_*.png - Visualização dos clusters GMM")
print(f"  5. clusters_dbscan_*.png - Visualização dos clusters DBSCAN")
print(f"  6. dendrograma_*.png - Dendrogramas")
print(f"  7. comparacao_silhouette_scores.png - Comparação de métodos")
print(f"  8. clusters_resultados_*.xlsx - Resultados com labels")
print(f"  9. resumo_geral_clusterizacao.xlsx - Resumo comparativo")