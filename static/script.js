function updateTimestamp() {
    const now = new Date().toLocaleTimeString();
    document.getElementById('timestamp').textContent = now;
}

function formatValue(value, suffix = '', decimals = 1) {
    if (value === null || value === undefined || value === '') return '--';
    const number = Number(value);
    if (!Number.isFinite(number)) return value;
    return number.toFixed(decimals) + suffix;
}

function formatAge(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return 'Waiting for data';
    if (seconds < 10) return 'Live';
    if (seconds < 60) return `${Math.round(seconds)}s ago`;
    return `${Math.round(seconds / 60)}m ago`;
}

function setCollectorUi(status) {
    const running = Boolean(status.running);
    const ble = status.ble || {};
    const bleState = ble.state || 'unknown';

    document.getElementById('collector-status').textContent = running
        ? `Collector: running (PID ${status.pid})`
        : 'Collector: stopped';
    document.getElementById('ble-status').textContent = `BLE: ${bleState}`;
    document.getElementById('collector-start').disabled = running;
    document.getElementById('collector-stop').disabled = !running;
}

async function loadCollectorStatus() {
    try {
        const response = await fetch('/api/collector/status');
        const status = await response.json();
        setCollectorUi(status);
    } catch (error) {
        console.error('Error loading collector status:', error);
        document.getElementById('collector-status').textContent = 'Collector: unknown';
    }
}

async function setCollectorRunning(shouldRun) {
    const endpoint = shouldRun ? '/api/collector/start' : '/api/collector/stop';
    const startButton = document.getElementById('collector-start');
    const stopButton = document.getElementById('collector-stop');

    startButton.disabled = true;
    stopButton.disabled = true;

    try {
        const response = await fetch(endpoint, { method: 'POST' });
        const status = await response.json();
        setCollectorUi(status);
        loadLiveSensorData();
    } catch (error) {
        console.error('Error changing collector state:', error);
        document.getElementById('collector-status').textContent = 'Collector: command failed';
        loadCollectorStatus();
    }
}

async function loadLiveSensorData() {
    try {
        const response = await fetch('/api/live/latest');
        const data = await response.json();

        if (data.error) {
            document.getElementById('live-status').textContent = data.error;
            return;
        }

        const latest = data.latest;
        document.getElementById('live-status').textContent = formatAge(data.age_seconds);
        document.getElementById('live-session').textContent = `Session: ${data.session_id || '--'} (${data.label || '--'})`;
        document.getElementById('live-file').textContent = `File: ${data.source_file}`;
        document.getElementById('live-rows').textContent = `Rows: ${data.rows}`;

        document.getElementById('live-gsr').textContent = formatValue(latest.gsr_raw, '', 0);
        document.getElementById('live-temp').textContent = formatValue(latest.skin_temp_c, ' C', 2);
        document.getElementById('live-ppg').textContent = `${formatValue(latest.red, '', 0)} / ${formatValue(latest.ir, '', 0)}`;
        document.getElementById('live-acc').textContent = [
            formatValue(latest.acc_x, '', 3),
            formatValue(latest.acc_y, '', 3),
            formatValue(latest.acc_z, '', 3)
        ].join(' / ');
        document.getElementById('live-time').textContent = latest.timestamp || '--';

        const livePrediction = data.live_prediction;
        if (livePrediction && livePrediction.prediction) {
            document.getElementById('live-prediction').textContent = livePrediction.prediction;
            const confidence = livePrediction.confidence === null || livePrediction.confidence === undefined
                ? '--'
                : (livePrediction.confidence * 100).toFixed(1) + '%';
            const overrideReason = livePrediction.override_reason
                ? `, ${livePrediction.override_reason}`
                : '';
            const windowText = livePrediction.sequence_windows && livePrediction.window_seconds
                ? `${livePrediction.sequence_windows} x ${livePrediction.window_seconds}s windows, ${livePrediction.window_rows} rows`
                : `${livePrediction.window_rows} rows`;
            document.getElementById('live-confidence').textContent =
                `LSTM confidence ${confidence}, ${windowText}${overrideReason}`;
        } else if (livePrediction && livePrediction.error) {
            document.getElementById('live-prediction').textContent = '--';
            document.getElementById('live-confidence').textContent = livePrediction.error;
        } else {
            document.getElementById('live-prediction').textContent = '--';
            document.getElementById('live-confidence').textContent = 'Waiting for a valid window';
        }
    } catch (error) {
        console.error('Error loading live sensor data:', error);
        document.getElementById('live-status').textContent = 'Connection error';
    }
}

async function loadPredictions() {
    try {
        const response = await fetch('/api/live/summary');
        const data = await response.json();

        document.getElementById('total-windows').textContent = data.total_windows;
        document.getElementById('stress-count').textContent = data.stress_predictions;
        document.getElementById('no-stress-count').textContent = data.no_stress_predictions;

        if (data.error) {
            console.info(data.error);
        }
    } catch (error) {
        console.error('Error loading live summary:', error);
    }
}

function initDashboard() {
    updateTimestamp();
    document.getElementById('collector-start').addEventListener('click', () => setCollectorRunning(true));
    document.getElementById('collector-stop').addEventListener('click', () => setCollectorRunning(false));
    loadCollectorStatus();
    loadLiveSensorData();
    loadPredictions();

    setInterval(() => {
        loadLiveSensorData();
        loadCollectorStatus();
    }, 3000);

    setInterval(() => {
        updateTimestamp();
        loadPredictions();
    }, 30000);
}

document.addEventListener('DOMContentLoaded', initDashboard);
