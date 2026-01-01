import React, { useState } from 'react';
import { Upload, Activity, Moon, Clock, AlertCircle, CheckCircle } from 'lucide-react';

export default function SleepStageApp() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('checking');
  const [debugInfo, setDebugInfo] = useState([]);

  // Check backend status on mount
  React.useEffect(() => {
    checkBackend();
  }, []);

  const addDebug = (msg) => {
    const timestamp = new Date().toLocaleTimeString();
    setDebugInfo(prev => [...prev, `[${timestamp}] ${msg}`]);
    console.log(msg);
  };

  const checkBackend = async () => {
    addDebug('Checking backend status...');
    try {
      const response = await fetch('http://localhost:8000/', {
        method: 'GET',
      });
      
      if (response.ok) {
        const data = await response.json();
        setBackendStatus('connected');
        addDebug(`✅ Backend connected: ${data.status}`);
        addDebug(`Model loaded: ${data.model_loaded}`);
        addDebug(`Device: ${data.device}`);
      } else {
        setBackendStatus('error');
        addDebug(`❌ Backend returned status: ${response.status}`);
      }
    } catch (err) {
      setBackendStatus('disconnected');
      addDebug(`❌ Cannot connect to backend: ${err.message}`);
      setError('Backend server is not reachable. Make sure it\'s running on http://localhost:8000');
    }
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile && selectedFile.name.endsWith('.edf')) {
      setFile(selectedFile);
      setError(null);
      addDebug(`File selected: ${selectedFile.name} (${(selectedFile.size / 1024 / 1024).toFixed(2)} MB)`);
    } else {
      setError('Please select a valid .edf file');
      setFile(null);
      addDebug('❌ Invalid file type selected');
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a file first');
      return;
    }

    if (backendStatus !== 'connected') {
      setError('Backend is not connected. Please check if the server is running.');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);
    addDebug(`Starting upload: ${file.name}`);

    const formData = new FormData();
    formData.append('file', file);

    try {
      addDebug('Sending request to backend...');
      
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData,
      });

      addDebug(`Response status: ${response.status}`);

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }));
        throw new Error(errorData.detail || `Server error: ${response.status}`);
      }

      const data = await response.json();
      addDebug(`✅ Received ${data.total_epochs} predictions`);
      setResults(data);
      
    } catch (err) {
      const errorMsg = err.message || 'Unknown error occurred';
      addDebug(`❌ Error: ${errorMsg}`);
      setError(`Error: ${errorMsg}`);
      console.error('Full error:', err);
    } finally {
      setLoading(false);
    }
  };

  const getStageColor = (stage) => {
    const colors = {
      'Wake': 'bg-yellow-100 text-yellow-800 border-yellow-300',
      'N1': 'bg-blue-100 text-blue-800 border-blue-300',
      'N2': 'bg-indigo-100 text-indigo-800 border-indigo-300',
      'N3': 'bg-purple-100 text-purple-800 border-purple-300',
      'REM': 'bg-pink-100 text-pink-800 border-pink-300',
    };
    return colors[stage] || 'bg-gray-100 text-gray-800 border-gray-300';
  };

  const getStageSummary = () => {
    if (!results) return null;
    
    const summary = {};
    results.predictions.forEach(pred => {
      summary[pred.stage] = (summary[pred.stage] || 0) + 1;
    });
    
    return summary;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-50 via-purple-50 to-pink-50 p-8">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center mb-4">
            <Moon className="w-12 h-12 text-indigo-600 mr-3" />
            <h1 className="text-4xl font-bold text-gray-800">Sleep Stage Classifier</h1>
          </div>
          <p className="text-gray-600">Upload an EDF file to predict sleep stages for each 30-second epoch</p>
          
          {/* Backend Status Indicator */}
          <div className="mt-4 flex items-center justify-center gap-2">
            {backendStatus === 'connected' && (
              <div className="flex items-center text-green-600">
                <CheckCircle className="w-5 h-5 mr-1" />
                <span className="text-sm font-medium">Backend Connected</span>
              </div>
            )}
            {backendStatus === 'disconnected' && (
              <div className="flex items-center text-red-600">
                <AlertCircle className="w-5 h-5 mr-1" />
                <span className="text-sm font-medium">Backend Disconnected</span>
                <button 
                  onClick={checkBackend}
                  className="ml-2 text-xs underline hover:no-underline"
                >
                  Retry
                </button>
              </div>
            )}
            {backendStatus === 'checking' && (
              <div className="flex items-center text-gray-600">
                <Activity className="w-5 h-5 mr-1 animate-spin" />
                <span className="text-sm font-medium">Checking Backend...</span>
              </div>
            )}
          </div>
        </div>

        {/* Upload Section */}
        <div className="bg-white rounded-xl shadow-lg p-8 mb-6">
          <div className="flex flex-col items-center">
            <div className="w-full max-w-md">
              <label className="flex flex-col items-center justify-center w-full h-48 border-2 border-dashed border-indigo-300 rounded-lg cursor-pointer hover:bg-indigo-50 transition-colors">
                <div className="flex flex-col items-center justify-center pt-5 pb-6">
                  <Upload className="w-12 h-12 text-indigo-400 mb-3" />
                  <p className="mb-2 text-sm text-gray-600">
                    <span className="font-semibold">Click to upload</span> or drag and drop
                  </p>
                  <p className="text-xs text-gray-500">EDF files only</p>
                  {file && (
                    <div className="mt-3 text-center">
                      <p className="text-sm text-indigo-600 font-medium">{file.name}</p>
                      <p className="text-xs text-gray-500">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
                    </div>
                  )}
                </div>
                <input
                  type="file"
                  className="hidden"
                  accept=".edf"
                  onChange={handleFileChange}
                />
              </label>
              
              <button
                onClick={handleUpload}
                disabled={!file || loading || backendStatus !== 'connected'}
                className="w-full mt-4 bg-indigo-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-indigo-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors flex items-center justify-center"
              >
                {loading ? (
                  <>
                    <Activity className="w-5 h-5 mr-2 animate-spin" />
                    Processing...
                  </>
                ) : (
                  <>
                    <Activity className="w-5 h-5 mr-2" />
                    Analyze Sleep Stages
                  </>
                )}
              </button>
            </div>
          </div>

          {error && (
            <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start">
              <AlertCircle className="w-5 h-5 text-red-600 mr-2 mt-0.5 flex-shrink-0" />
              <div className="flex-1">
                <p className="text-red-700">{error}</p>
                {backendStatus === 'disconnected' && (
                  <div className="mt-2 text-sm text-red-600">
                    <p className="font-semibold">Troubleshooting:</p>
                    <ul className="list-disc list-inside mt-1 space-y-1">
                      <li>Make sure the backend server is running: <code className="bg-red-100 px-1 rounded">python backend.py</code></li>
                      <li>Check that it's running on port 8000</li>
                      <li>Look for any error messages in the terminal</li>
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Debug Console */}
          {debugInfo.length > 0 && (
            <div className="mt-4">
              <details className="bg-gray-50 border border-gray-200 rounded-lg p-4">
                <summary className="cursor-pointer text-sm font-medium text-gray-700 hover:text-gray-900">
                  Debug Log ({debugInfo.length} messages)
                </summary>
                <div className="mt-3 max-h-40 overflow-y-auto">
                  <div className="space-y-1 font-mono text-xs text-gray-600">
                    {debugInfo.map((msg, idx) => (
                      <div key={idx}>{msg}</div>
                    ))}
                  </div>
                </div>
              </details>
            </div>
          )}
        </div>

        {/* Results Section */}
        {results && (
          <div className="space-y-6">
            {/* Summary Cards */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4">
              {Object.entries(getStageSummary()).map(([stage, count]) => (
                <div key={stage} className={`p-4 rounded-lg border-2 ${getStageColor(stage)}`}>
                  <div className="text-2xl font-bold">{count}</div>
                  <div className="text-sm font-medium">{stage}</div>
                  <div className="text-xs opacity-75">{(count * 0.5).toFixed(1)} min</div>
                </div>
              ))}
            </div>

            {/* Detailed Results */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <div className="flex items-center mb-4">
                <Clock className="w-6 h-6 text-indigo-600 mr-2" />
                <h2 className="text-2xl font-bold text-gray-800">Epoch-by-Epoch Analysis</h2>
              </div>
              <p className="text-gray-600 mb-4">
                Total duration: {(results.total_epochs * 0.5).toFixed(1)} minutes ({results.total_epochs} epochs)
              </p>
              
              <div className="max-h-96 overflow-y-auto">
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                  {results.predictions.map((pred, idx) => (
                    <div
                      key={idx}
                      className={`p-3 rounded-lg border ${getStageColor(pred.stage)}`}
                    >
                      <div className="flex justify-between items-center">
                        <span className="font-semibold">Epoch {pred.epoch}</span>
                        <span className="text-sm">{pred.time}</span>
                      </div>
                      <div className="mt-1">
                        <span className="font-bold">{pred.stage}</span>
                        <span className="text-xs ml-2 opacity-75">
                          {(pred.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}