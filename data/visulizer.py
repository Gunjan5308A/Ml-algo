
def create_plot(
    X, y,
    title="Data Visualization",
    xlabel="X-axis",
    ylabel="Y-axis",
    color="blue",
    alpha=0.6,
    line_color="red"
):
    fig = f"""
from matplotlib import pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

fig, ax = plt.subplots()

sns.regplot(
    x={X},
    y={y},
    ax=ax,
    color="{color}",
    label="Data Points",
    scatter_kws={{"alpha": {alpha}}},
    line_kws={{"color": "{line_color}"}},
    ci=None
)

ax.set_title("{title}")
ax.set_xlabel("{xlabel}")
ax.set_ylabel("{ylabel}")
ax.legend(title="Class")
plt.show()
"""
    return fig


def plot_classification_data(
    X,
    y,
    title="Classification Data Visualization",
    xlabel="Feature 1",
    ylabel="Feature 2"
):
    fig = f"""
from matplotlib import pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

fig, ax = plt.subplots(figsize=(8, 6))

scatter = ax.scatter(
    {X}[:, 0],
    {X}[:, 1],
    c={y},
    cmap="viridis",
    edgecolor="k",
    s=50
)

ax.set_title("{title}")
ax.set_xlabel("{xlabel}")
ax.set_ylabel("{ylabel}")

fig.colorbar(scatter, ax=ax, label="Class")
plt.show()
"""
    return fig
