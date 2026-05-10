/**
 * WorkerPoolManager dynamically creates and manages a pool of Web Workers.
 * It queues tasks and assigns them to idle workers to prevent blocking the main UI thread.
 */
export class WorkerPool {
    constructor(workerScriptUrl, maxWorkers = navigator.hardwareConcurrency || 4) {
        this.workerScriptUrl = workerScriptUrl;
        this.maxWorkers = maxWorkers;
        
        this.workers = [];      // Array of worker objects { worker, isBusy }
        this.taskQueue = [];    // Queue of pending tasks { payload, resolve, reject }
        this.taskIdCounter = 0;
        
        // Pyodide specific
        this.pyodideWorker = null;
        this.pyodideTaskQueue = [];
        this.isPyodideBusy = false;
        this.currentPyodideResolve = null;
        this.currentPyodideReject = null;

        this._initializePool();
        this._initializePyodideWorker();
    }

    _initializePool() {
        for (let i = 0; i < this.maxWorkers; i++) {
            const worker = new Worker(this.workerScriptUrl, { type: 'module' });
            
            worker.onmessage = (e) => this._handleWorkerMessage(i, e.data);
            worker.onerror = (err) => this._handleWorkerError(i, err);
            
            this.workers.push({
                worker: worker,
                isBusy: false,
                currentResolve: null,
                currentReject: null
            });
        }
    }

    _initializePyodideWorker() {
        // Construct the URL directly based on the compute worker's location
        const pyodideUrl = this.workerScriptUrl.replace('compute.worker.js', 'pyodide.worker.js');
        this.pyodideWorker = new Worker(pyodideUrl);
        
        this.pyodideWorker.onmessage = (e) => {
            const data = e.data;
            if (data.type === 'STATUS' || data.type === 'READY' || data.type === 'ERROR') {
                if (this.onPyodideStatus) {
                    this.onPyodideStatus(data.type, data.status || data.error);
                } else {
                    console.log('Pyodide Worker:', data.status || data.error || data.type);
                }
                return;
            }

            if (data.error) {
                if (this.currentPyodideReject) this.currentPyodideReject(new Error(data.error));
            } else {
                if (this.currentPyodideResolve) this.currentPyodideResolve(data.result);
            }
            
            this._freePyodideWorker();
        };

        this.pyodideWorker.onerror = (err) => {
            if (this.currentPyodideReject) this.currentPyodideReject(err);
            else {
                console.error('Pyodide worker error:', err);
                if (this.onPyodideStatus) this.onPyodideStatus('ERROR', err.message || "Worker load failed");
            }
            this._freePyodideWorker();
        };
    }

    /**
     * Submit a task to the pool.
     * @param {Object} payload - The message to send to the worker.
     * @returns {Promise} Resolves with the worker's result.
     */
    execute(payload) {
        return new Promise((resolve, reject) => {
            const taskId = ++this.taskIdCounter;
            const task = { taskId, payload, resolve, reject };
            
            const idleWorkerIndex = this.workers.findIndex(w => !w.isBusy);
            
            if (idleWorkerIndex !== -1) {
                this._assignTask(idleWorkerIndex, task);
            } else {
                this.taskQueue.push(task);
            }
        });
    }

    _assignTask(workerIndex, task) {
        const workerInfo = this.workers[workerIndex];
        workerInfo.isBusy = true;
        workerInfo.currentResolve = task.resolve;
        workerInfo.currentReject = task.reject;
        
        // Add taskId to payload so worker can echo it back if needed
        const message = { ...task.payload, taskId: task.taskId };
        workerInfo.worker.postMessage(message);
    }

    _handleWorkerMessage(workerIndex, data) {
        const workerInfo = this.workers[workerIndex];
        
        if (data.error) {
            workerInfo.currentReject(new Error(data.error));
        } else {
            workerInfo.currentResolve(data);
        }
        
        this._freeWorker(workerIndex);
    }

    _handleWorkerError(workerIndex, error) {
        const workerInfo = this.workers[workerIndex];
        if (workerInfo.currentReject) {
            workerInfo.currentReject(error);
        } else {
            console.error(`Worker ${workerIndex} encountered an unhandled error:`, error);
        }
        
        this._freeWorker(workerIndex);
    }

    _freeWorker(workerIndex) {
        const workerInfo = this.workers[workerIndex];
        workerInfo.isBusy = false;
        workerInfo.currentResolve = null;
        workerInfo.currentReject = null;

        if (this.taskQueue.length > 0) {
            const nextTask = this.taskQueue.shift();
            this._assignTask(workerIndex, nextTask);
        }
    }

    /**
     * Submit a task specifically to the Pyodide worker.
     */
    executePyodide(payload) {
        return new Promise((resolve, reject) => {
            const taskId = ++this.taskIdCounter;
            const task = { taskId, payload, resolve, reject };
            
            if (!this.isPyodideBusy) {
                this._assignPyodideTask(task);
            } else {
                this.pyodideTaskQueue.push(task);
            }
        });
    }

    _assignPyodideTask(task) {
        this.isPyodideBusy = true;
        this.currentPyodideResolve = task.resolve;
        this.currentPyodideReject = task.reject;
        
        const message = { ...task.payload, taskId: task.taskId };
        this.pyodideWorker.postMessage(message);
    }

    _freePyodideWorker() {
        this.isPyodideBusy = false;
        this.currentPyodideResolve = null;
        this.currentPyodideReject = null;

        if (this.pyodideTaskQueue.length > 0) {
            const nextTask = this.pyodideTaskQueue.shift();
            this._assignPyodideTask(nextTask);
        }
    }

    /**
     * Terminate all workers in the pool.
     */
    terminateAll() {
        this.workers.forEach(w => w.worker.terminate());
        this.workers = [];
        this.taskQueue.forEach(task => task.reject(new Error('Worker pool terminated')));
        this.taskQueue = [];

        if (this.pyodideWorker) {
            this.pyodideWorker.terminate();
            this.pyodideWorker = null;
        }
        this.pyodideTaskQueue.forEach(task => task.reject(new Error('Worker pool terminated')));
        this.pyodideTaskQueue = [];
    }
}
