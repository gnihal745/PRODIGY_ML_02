from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)


@app.route('/')
def home():
    return render_template('upload.html')


@app.route('/analyze', methods=['POST'])
def analyze():

    if 'file' not in request.files:
        return "No file selected"

    file = request.files['file']

    if file.filename == '':
        return "Please select a CSV file"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return f"Error reading file: {e}"

    # Required columns check
    required_columns = [
        'Annual Income (k$)',
        'Spending Score (1-100)'
    ]

    for col in required_columns:
        if col not in df.columns:
            return f"Column '{col}' not found in dataset"

    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    # K-Means Model
    kmeans = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    df['Cluster'] = kmeans.fit_predict(X)

    # -----------------------------
    # Dashboard Statistics
    # -----------------------------

    total_customers = len(df)

    avg_income = round(
        df['Annual Income (k$)'].mean(),
        2
    )

    avg_spending = round(
        df['Spending Score (1-100)'].mean(),
        2
    )

    # Cluster Summary
    cluster_stats = []

    for cluster in sorted(df['Cluster'].unique()):

        cluster_df = df[df['Cluster'] == cluster]

        customer_count = len(cluster_df)

        mean_income = round(
            cluster_df['Annual Income (k$)'].mean(),
            2
        )

        mean_spending = round(
            cluster_df['Spending Score (1-100)'].mean(),
            2
        )

        # AI Insight
        if mean_income > 70 and mean_spending > 60:
            insight = "Premium Customers"
        elif mean_income > 70 and mean_spending <= 60:
            insight = "Potential High-Value Customers"
        elif mean_income <= 40 and mean_spending > 60:
            insight = "Frequent Buyers"
        elif mean_income <= 40 and mean_spending <= 40:
            insight = "Budget Customers"
        else:
            insight = "Regular Customers"

        cluster_stats.append({
            "cluster": int(cluster),
            "customers": customer_count,
            "avg_income": mean_income,
            "avg_spending": mean_spending,
            "insight": insight
        })

    # -----------------------------
    # Cluster Visualization
    # -----------------------------

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        df['Annual Income (k$)'],
        df['Spending Score (1-100)'],
        c=df['Cluster']
    )

    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker='X',
        s=300
    )

    plt.title("Customer Segmentation using K-Means")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")

    plt.savefig(
        os.path.join(STATIC_FOLDER, "cluster_plot.png"),
        bbox_inches='tight'
    )

    plt.close()

    # -----------------------------
    # Distribution Chart
    # -----------------------------

    distribution = df['Cluster'].value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    distribution.plot(kind='bar')

    plt.title("Customer Distribution by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Customers")

    plt.savefig(
        os.path.join(STATIC_FOLDER, "distribution.png"),
        bbox_inches='tight'
    )

    plt.close()

    # -----------------------------
    # Data Table
    # -----------------------------

    table = df.head(50).to_html(
        classes="table table-striped",
        index=False
    )

    return render_template(
        'result.html',
        total_customers=total_customers,
        avg_income=avg_income,
        avg_spending=avg_spending,
        total_clusters=5,
        cluster_stats=cluster_stats,
        table=table
    )


if __name__ == '__main__':
    app.run(debug=True)