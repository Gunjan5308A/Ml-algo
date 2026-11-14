from matplotlib import pyplot as plt
import seaborn as sns
from generate import generate_non_linear_data, linear_data_generator

#=====================================plot=======================================
def create_plot(X, y, title="Data Visualization", xlabel="X-axis", ylabel="Y-axis"):
    sns.set(style="whitegrid")
    fig, ax = plt.subplots()
    sns.regplot(x=X, y=y, ax=ax, color='blue', label='Data Points', scatter_kws={'alpha': 0.6}, line_kws={'color': 'red'}, ci=None)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title='Class')
    return fig

def plot_classification_data(X, y, title="Classification Data Visualization", xlabel="Feature 1", ylabel="Feature 2"):
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolor='k', s=50)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(scatter, ax=ax, label='Class')
    return fig

if __name__ == "__main__":
    # Example usage 


    X, y = linear_data_generator(n_samples=100, noise=20, random_state=42)
    create_plot(X, y, title="Linear Data Visualization", xlabel="Feature", ylabel="Target")

    
    X, y = generate_non_linear_data(n_samples=100, noise=20, random_state=42)
    plot_classification_data(X, y, title="Non-linear Data Visualization", xlabel="Feature 1", ylabel="Feature 2")

    plt.show()
    
