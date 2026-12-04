import plotly.express as px
from sklearn.decomposition import PCA
from transformers import GPT2Model

model = GPT2Model.from_pretrained("gpt2")

position_embeddings = model.wpe.weight

print("Shape position embeddings:", position_embeddings.size())
print("n_embd:", model.config.n_embd)
print("n_positions:", model.config.n_positions)

positions = position_embeddings[:50].detach().cpu().numpy()

pca = PCA(n_components=2, random_state=42)
reduced = pca.fit_transform(positions)

fig = px.scatter(
    x=reduced[:, 0],
    y=reduced[:, 1],
    text=[str(i) for i in range(len(reduced))],
    color=list(range(len(reduced))),
    title="Encodages positionnels GPT-2 (PCA, positions 0-49)",
    labels={"x": "PCA 1", "y": "PCA 2", "color": "Position"},
)
fig.write_html("TP1/positions_50.html")

positions = position_embeddings[:201].detach().cpu().numpy()
reduced = pca.fit_transform(positions)

fig = px.scatter(
    x=reduced[:, 0],
    y=reduced[:, 1],
    text=[str(i) for i in range(len(reduced))],
    color=list(range(len(reduced))),
    title="Encodages positionnels GPT-2 (PCA, positions 0-200)",
    labels={"x": "PCA 1", "y": "PCA 2", "color": "Position"},
)
fig.write_html("TP1/positions_200.html")
