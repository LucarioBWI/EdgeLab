importScripts("https://cdn.jsdelivr.net/pyodide/v0.25.0/full/pyodide.js");

let pyodide = null;
let isReady = false;

async function initPyodide() {
    try {
        self.postMessage({ type: 'STATUS', status: 'Loading Pyodide core...' });
        pyodide = await loadPyodide();
        
        self.postMessage({ type: 'STATUS', status: 'Loading pandas & scikit-learn...' });
        await pyodide.loadPackage(['pandas', 'scikit-learn']);
        
        self.postMessage({ type: 'STATUS', status: 'Pre-compiling WASM modules...' });
        await pyodide.runPythonAsync(`
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.decomposition import PCA
        `);
        
        isReady = true;
        self.postMessage({ type: 'READY' });
    } catch (e) {
        self.postMessage({ type: 'ERROR', error: 'Failed to initialize Pyodide: ' + e.message });
    }
}

// Start initialization immediately
initPyodide();

self.onmessage = async (e) => {
    if (!isReady) {
        self.postMessage({ taskId: e.data.taskId, error: "Pyodide is not yet ready." });
        return;
    }
    
    const { taskId, type, payload } = e.data;
    
    try {
        let result;
        if (type === 'WRANGLE') {
            result = handleWrangling(payload);
        } else if (type === 'CLUSTER_PYTHON') {
            result = handleClustering(payload);
        } else if (type === 'PCA') {
            result = handlePCA(payload);
        } else {
            throw new Error(`Unknown task type: ${type}`);
        }
        
        self.postMessage({ taskId, result });
    } catch (error) {
        self.postMessage({ taskId, error: error.message });
    }
};

function handleWrangling({ data, features, method }) {
    // We use Pyodide's globals to pass data back and forth
    pyodide.globals.set('raw_data', data);
    pyodide.globals.set('features', features);
    
    const pythonCode = `
import pandas as pd
import json

df = pd.DataFrame(raw_data.to_py())

if '${method}' == 'dropna':
    df = df.dropna(subset=features.to_py())
elif '${method}' == 'fill_mean':
    df[features.to_py()] = df[features.to_py()].fillna(df[features.to_py()].mean())
elif '${method}' == 'fill_median':
    df[features.to_py()] = df[features.to_py()].fillna(df[features.to_py()].median())

# Convert back to dict for JS
result = json.loads(df.to_json(orient='records'))
result
    `;
    
    const result = pyodide.runPython(pythonCode);
    return result.toJs({ dict_converter: Object.fromEntries });
}

function handlePCA({ data, n_components }) {
    pyodide.globals.set('raw_data', data);
    
    const pythonCode = `
from sklearn.decomposition import PCA
import pandas as pd
import json

df = pd.DataFrame(raw_data.to_py())
pca = PCA(n_components=${n_components})
transformed = pca.fit_transform(df)

# Create new dataframe with PCA columns
pca_df = pd.DataFrame(transformed, columns=[f"PC{i+1}" for i in range(${n_components})])
result = json.loads(pca_df.to_json(orient='records'))
result
    `;
    
    const result = pyodide.runPython(pythonCode);
    return result.toJs({ dict_converter: Object.fromEntries });
}

function handleClustering({ algorithm, data, params }) {
    // ── Efficient data transfer ──────────────────────────────────────
    // Flatten the 2D JS array into a Float64Array.
    // Pyodide converts TypedArrays to memoryviews that numpy can wrap
    // in near-zero time, vs. to_py() on nested arrays which is O(n*m)
    // Python object allocations and takes minutes on 100k+ rows.
    const nRows = data.length;
    const nCols = data[0].length;
    const flat = new Float64Array(nRows * nCols);
    for (let i = 0; i < nRows; i++) {
        for (let j = 0; j < nCols; j++) {
            flat[i * nCols + j] = data[i][j];
        }
    }

    pyodide.globals.set('flat_data', flat);
    pyodide.globals.set('n_rows', nRows);
    pyodide.globals.set('n_cols', nCols);
    pyodide.globals.set('params', params);

    let algoImport = "";
    let algoInit = "";

    if (algorithm === 'kmeans') {
        algoImport = "from sklearn.cluster import KMeans";
        algoInit = "model = KMeans(n_clusters=p.get('k', 3), random_state=42, n_init='auto')";
    } else if (algorithm === 'dbscan') {
        algoImport = "from sklearn.cluster import DBSCAN";
        algoInit = "model = DBSCAN(eps=p.get('epsilon', 0.3), min_samples=p.get('minSamples', 3), algorithm='ball_tree')";
    } else if (algorithm === 'agglomerative') {
        // For large datasets, use a kneighbors connectivity graph to avoid
        // computing the full O(n²) distance matrix which would OOM on 100k+ rows.
        algoImport = [
            "from sklearn.cluster import AgglomerativeClustering",
            "from sklearn.neighbors import kneighbors_graph"
        ].join("\n");
        algoInit = [
            "n_k = p.get('k', 3)",
            "link = p.get('linkage', 'ward')",
            "if X_sampled.shape[0] > 5000:",
            "    connectivity = kneighbors_graph(X_sampled, n_neighbors=min(30, X_sampled.shape[0]-1), include_self=False)",
            "    model = AgglomerativeClustering(n_clusters=n_k, linkage=link, connectivity=connectivity)",
            "else:",
            "    model = AgglomerativeClustering(n_clusters=n_k, linkage=link)"
        ].join("\n");
    }

    const pythonCode = `
import numpy as np
import math
${algoImport}

p = params.to_py()
X = np.asarray(flat_data.to_py()).reshape(int(n_rows), int(n_cols)).copy()

n_max = p.get('n_max', int(n_rows))
stride = max(1, int(math.ceil(int(n_rows) / n_max)))
X_sampled = X[::stride]

${algoInit}

model.fit(X_sampled)
labels_sampled = model.labels_

# Reconstruct full labels
labels = np.full(int(n_rows), -1, dtype=int)
labels[::stride] = labels_sampled

unsampled_handling = p.get('unsampledHandling', 'none')
if stride > 1 and unsampled_handling == 'fast-knn':
    from sklearn.neighbors import KNeighborsClassifier
    mask = np.ones(int(n_rows), dtype=bool)
    mask[::stride] = False
    
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_sampled, labels_sampled)
    
    X_omitted = X[mask]
    labels[mask] = knn.predict(X_omitted)

centroids = model.cluster_centers_.tolist() if hasattr(model, 'cluster_centers_') else []

result_dict = {
    "labels": labels.tolist(),
    "centroids": centroids
}
result_dict
    `;

    const proxy = pyodide.runPython(pythonCode);
    const pyResult = proxy.toJs({ dict_converter: Object.fromEntries });
    
    let labels = pyResult.labels;
    const centroids = pyResult.centroids;
    
    if (params.unsampledHandling === 'centroid-assignment' && centroids.length > 0) {
        labels = assignToNearestCentroid(data, labels, centroids);
    }

    return { clusters: labels };
}

function assignToNearestCentroid(data, labels, centroids) {
    const numPoints = data.length;
    const numCentroids = centroids.length;
    const dimensions = centroids[0].length;
    
    for (let i = 0; i < numPoints; i++) {
        if (labels[i] !== -1) continue;
        
        const point = data[i];
        let minDistanceSq = Infinity;
        let nearestCentroidIndex = -1;
        
        for (let j = 0; j < numCentroids; j++) {
            const centroid = centroids[j];
            let distSq = 0;
            for (let d = 0; d < dimensions; d++) {
                const diff = point[d] - centroid[d];
                distSq += diff * diff;
            }
            if (distSq < minDistanceSq) {
                minDistanceSq = distSq;
                nearestCentroidIndex = j;
            }
        }
        labels[i] = nearestCentroidIndex;
    }
    return labels;
}
