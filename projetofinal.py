# Criação de Dashboard com Streamlit
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="S&M Business Analytics", page_icon="📊", layout="wide")

# =====================================
# PERSONALIZAÇÃO CSS
# =====================================
st.markdown("""
<style>
    h1 { color: #00BFFF !important; }
    [data-testid="stMetric"] { background-color: #1E293B; padding: 20px; border-radius: 12px; }
    [data-testid="stMetricValue"] { color: #38BDF8 !important; font-size: 32px; font-weight: bold; }
    [data-testid="stMetricLabel"] { color: #FFFFFF !important; }
</style>
""", unsafe_allow_html=True)

cores = ["#0068C9", "#FF4B4B", "#29B09D", "#FACA2B", "#803DF5", "#FF8700"]
cores_status = {"Não defeituosa": "#29B09D", "Defeituosa": "#FF4B4B"}

# Coluna da base -> nome exibido
variaveis = {
    "producao_unidades": "Produção (unidades)",
    "vibracao_mm_s": "Vibração (mm/s)",
    "corrente_a": "Corrente (A)",
    "temperatura_c": "Temperatura (°C)"
}


def mostrar(fig, area):
    fig.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font_color="#31333F")
    area.plotly_chart(fig, theme=None)


# =====================================
# BARRA LATERAL
# =====================================
st.sidebar.title("UNISENAI")
st.sidebar.subheader("Pós-graduação")
st.sidebar.write("Data Science e Big Data na Indústria")
st.sidebar.divider()
st.sidebar.subheader("Disciplina")
st.sidebar.write("Python para Data Science")
st.sidebar.write("Professor: Daniel Vieira")
st.sidebar.write("Data: 05/12/2026")
st.sidebar.divider()
st.sidebar.subheader("Tecnologias utilizadas")
st.sidebar.markdown("""
- Python
- Pandas
- Plotly
- Streamlit
- Scikit-learn
""")

# =====================================
# ÁREA PRINCIPAL
# =====================================
st.title("S&M Business Analytics")
st.subheader("Dashboard de monitoramento de máquinas industriais")
st.markdown("""
Esta aplicação analisa dados de produção e sensores de máquinas industriais,
utilizando visualização de dados e o algoritmo de aprendizado de máquina K-Means.
""")

st.sidebar.divider()
st.sidebar.subheader("Configurações da análise")
arquivo = st.sidebar.file_uploader("Selecione a base de máquinas", type=["csv"])

if arquivo is not None:

    # =====================================
    # LEITURA E VALIDAÇÃO
    # =====================================
    try:
        df = pd.read_csv(arquivo)
    except Exception as erro:
        st.error(f"Erro ao carregar o arquivo: {erro}")
        st.stop()

    colunas_necessarias = ["maquina", "turno", *variaveis, "status"]

    if not set(colunas_necessarias).issubset(df.columns):
        st.error("A base não possui as colunas necessárias.")
        st.write("Colunas esperadas:", colunas_necessarias)
        st.stop()

    if df.empty:
        st.error("A base de dados está vazia.")
        st.stop()

    for coluna in variaveis:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    if df[colunas_necessarias].isnull().any().any():
        st.error("A base possui valores ausentes ou inválidos.")
        st.stop()

    df_original = df.copy()

    st.sidebar.success("Base carregada com sucesso!")
    st.sidebar.write(f"Arquivo: {arquivo.name}")
    st.sidebar.write(f"Registros: {len(df)}")
    st.sidebar.write(f"Colunas: {len(df.columns)}")
    st.sidebar.divider()

    # =====================================
    # FILTROS
    # =====================================
    turno = st.sidebar.selectbox("Selecione o turno", ["Todos", *sorted(df["turno"].unique())])

    X = df[list(variaveis)]
    quantidade_distinta = len(X.drop_duplicates())

    if quantidade_distinta < 6:
        st.error("A base precisa de ao menos 6 registros distintos para o K-Means.")
        st.stop()

    k = st.sidebar.slider("Número de clusters", 2, 6, 3)

    df_turno = df if turno == "Todos" else df[df["turno"] == turno]

    # =====================================
    # INDICADORES (KPIs)
    # =====================================
    defeituosa = df_turno["status"] == "Defeituosa"

    col1, col2, col3 = st.columns(3)
    col1.metric("Total de máquinas", df_turno["maquina"].nunique())
    col2.metric("Máquinas defeituosas", df_turno.loc[defeituosa, "maquina"].nunique())
    col3.metric("Percentual de defeituosas", f"{defeituosa.mean():.1%}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Temperatura média", f"{df_turno['temperatura_c'].mean():.2f} °C")
    col2.metric("Corrente média", f"{df_turno['corrente_a'].mean():.2f} A")
    col3.metric("Vibração média", f"{df_turno['vibracao_mm_s'].mean():.2f} mm/s")
    st.divider()

    # =====================================
    # ANÁLISE DAS MÁQUINAS
    # =====================================
    st.subheader(f"Análise das máquinas - Turno: {turno}")
    col1, col2 = st.columns(2)

    situacao = df_turno["status"].value_counts().reset_index()
    fig_setor = px.pie(
        situacao, names="status", values="count", color="status",
        color_discrete_map=cores_status, template="plotly_white",
        title="Distribuição das máquinas por status"
    )
    fig_setor.update_traces(textinfo="label+percent")
    mostrar(fig_setor, col1)

    producao = df_turno.groupby("turno", as_index=False)["producao_unidades"].sum()
    mostrar(px.bar(
        producao, x="turno", y="producao_unidades", text_auto=True,
        color_discrete_sequence=cores, template="plotly_white",
        title="Produção total por turno", labels=variaveis
    ), col2)

    col1, col2 = st.columns(2)

    contagem = df_turno.groupby(["turno", "status"], as_index=False).size()
    mostrar(px.bar(
        contagem, x="turno", y="size", color="status", barmode="group", text_auto=True,
        color_discrete_map=cores_status, template="plotly_white",
        title="Máquinas por turno e status", labels={"size": "Quantidade"}
    ), col1)

    mostrar(px.scatter(
        df_turno, x="vibracao_mm_s", y="temperatura_c", color="status",
        hover_data=["maquina", "turno"], color_discrete_map=cores_status,
        template="plotly_white", title="Vibração x temperatura por status", labels=variaveis
    ), col2)

    # =====================================
    # MACHINE LEARNING - K-MEANS
    # =====================================
    st.divider()
    st.subheader("Agrupamento com K-Means")
    st.caption(
        "Usa produção, vibração, corrente e temperatura padronizadas de todos os registros "
        "(o filtro de turno não se aplica). O status não entra no modelo."
    )

    X_normalizado = StandardScaler().fit_transform(X)
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = modelo.fit_predict(X_normalizado).astype(str)
    ordem = {"cluster": [str(i) for i in range(k)]}

    col1, col2 = st.columns(2)

    mostrar(px.scatter(
        df, x="vibracao_mm_s", y="temperatura_c", color="cluster",
        hover_data=["maquina", "turno", "status"], color_discrete_sequence=cores,
        category_orders=ordem, template="plotly_white",
        title=f"Vibração x temperatura por cluster - K = {k}", labels=variaveis
    ), col1)

    por_cluster = df.groupby(["cluster", "status"], as_index=False).size()
    fig_cluster = px.bar(
        por_cluster, x="cluster", y="size", color="status", barmode="group", text_auto=True,
        color_discrete_map=cores_status, category_orders=ordem, template="plotly_white",
        title="Defeituosas e não defeituosas por cluster", labels={"size": "Quantidade"}
    )
    fig_cluster.update_xaxes(type="category")
    mostrar(fig_cluster, col2)

    st.write("Características operacionais médias de cada cluster")
    perfil = df.groupby("cluster")[list(variaveis)].mean().round(2).rename(columns=variaveis)
    perfil["Máquinas"] = df.groupby("cluster").size()
    perfil["% defeituosas"] = (
        df["status"].eq("Defeituosa").groupby(df["cluster"]).mean() * 100
    ).round(1)
    st.dataframe(perfil)

    # Método do cotovelo (apoio à escolha de K)
    limite = min(10, quantidade_distinta)
    inercias = [
        KMeans(n_clusters=i, random_state=42, n_init=10).fit(X_normalizado).inertia_
        for i in range(1, limite + 1)
    ]
    fig_cotovelo = px.line(
        x=range(1, limite + 1), y=inercias, markers=True, template="plotly_white",
        title="Método do cotovelo", labels={"x": "Número de clusters", "y": "Inércia"}
    )
    fig_cotovelo.add_vline(x=k, line_dash="dash", line_color="red", annotation_text=f"K = {k}")
    fig_cotovelo.update_xaxes(dtick=1)
    mostrar(fig_cotovelo, st)

    # =====================================
    # BASE DE DADOS E EXPORTAÇÃO
    # =====================================
    st.divider()

    with st.expander("Visualizar base de dados original"):
        st.dataframe(df_original)

    with st.expander("Visualizar resultados do agrupamento"):
        st.dataframe(df)

    st.download_button(
        label="Baixar resultados do agrupamento",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="maquinas_agrupadas.csv",
        mime="text/csv"
    )

else:
    st.info("Selecione uma base de máquinas CSV na barra lateral para iniciar a análise.")

st.divider()
st.caption("Python para Data Science | UNISENAI | 2026")