let latestStatusRequestSeq = 0;

function _renderStatusData(data) {
    const now = Date.now() / 1000;
    const tasks = data.tasks || [];
    _renderTopStats(data);
    _renderQueueCounters(data);
    _updateTelemetryState(data, now);
    const historicalSpeeds = _refreshHistoryAndTabs(data);
    _autoScrollTaskBuffers();
    _renderAnalyticsGrid(data);
    _renderHardwarePool(data);
    _renderActiveTaskList(data, now, historicalSpeeds);
    bindToggleHandlers();
    _cleanupTimelineForTasks(tasks);
    _renderLastUpdate();
}

async function updateStats() {
    if (!refreshEnabled) return;
    const requestSeq = ++latestStatusRequestSeq;
    try {
        const data = await _fetchStatusData();
        if (requestSeq !== latestStatusRequestSeq) {
            return;
        }
        if (!_hasValidStatusData(data)) {
            return;
        }
        _renderStatusData(data);
    } catch (e) { console.error(e); }
}

async function _fetchStatusData() {
    const response = await fetch('/status', { headers: getAuthHeaders() });
    if (!response.ok) {
        console.warn('Status fetch failed:', response.status, response.statusText);
        return null;
    }
    return response.json();
}

function _hasValidStatusData(data) {
    if (data?.system) {
        return true;
    }
    console.warn('Incomplete status data received');
    return false;
}

function _renderTopStats(data) {
    // version_display carries the image edition (e.g. "1.4.0 intel"); fall back to the
    // bare version for older payloads that predate it.
    document.getElementById('app-version').innerText = `Version ${data.version_display || data.version}`;
    document.getElementById('app-cpu-val').innerText = `${data.system.app_cpu_percent}%`;
    document.getElementById('app-cpu-bar').style.width = `${Math.min(100, data.system.app_cpu_percent)}%`;
    document.getElementById('sys-cpu-val').innerText = `${Math.round(data.system.cpu_percent)}%`;
    document.getElementById('sys-cpu-bar').style.width = `${data.system.cpu_percent}%`;
    document.getElementById('app-mem-val').innerText = `${data.system.app_memory_gb.toFixed(2)} GB`;
    document.getElementById('app-mem-bar').style.width = `${(data.system.app_memory_gb / data.system.memory_total_gb) * 100}%`;
    document.getElementById('sys-mem-val').innerText = `${data.system.memory_used_gb.toFixed(2)} / ${data.system.memory_total_gb.toFixed(2)} GB`;
    document.getElementById('sys-mem-bar').style.width = `${data.system.memory_percent}%`;
}

function _renderQueueCounters(data) {
    document.getElementById('active-val').innerText = String(data.active_sessions || 0);
    document.getElementById('queued-val').innerText = String(data.queued_sessions || 0);
}

function _updateTelemetryState(data, nowSec) {
    globalThis.lastStatusData = data;
    globalThis.currentTelemetry = data.telemetry_history || [];
    rollingTelemetryBuffer.push({
        timestamp: nowSec,
        system: data.system,
        telemetry: data.telemetry
    });
    globalThis.rollingTelemetryBuffer = rollingTelemetryBuffer.filter((h) => h.timestamp >= nowSec - 600);
    _prepopulateTelemetryHistory(data, nowSec);
}

function _prepopulateTelemetryHistory(data, nowSec) {
    if (rollingTelemetryBuffer.length !== 1) {
        return;
    }
    if (!data.telemetry_history || data.telemetry_history.length === 0) {
        return;
    }
    const serverHist = data.telemetry_history.filter((h) => h.timestamp >= nowSec - 600 && h.timestamp < nowSec);
    globalThis.rollingTelemetryBuffer = [...serverHist, ...rollingTelemetryBuffer];
}

function _refreshHistoryAndTabs(data) {
    globalThis.fullTaskHistory = data.history || [];
    const historicalSpeeds = calculateHistoricalSpeeds(data.history);
    if (currentTab === 'charts') {
        renderCharts();
    }
    if (currentTab === 'history') {
        renderHistory();
    }
    return historicalSpeeds;
}

function _autoScrollTaskBuffers() {
    setTimeout(() => {
        document.querySelectorAll('#task-list .live-text-box, #task-list .log-buffer').forEach((box) => {
            box.scrollTop = box.scrollHeight;
        });
    }, 100);
}

function _renderAnalyticsGrid(data) {
    if (!data.history_stats) {
        return;
    }
    document.getElementById('analytics-grid').innerHTML = `
                <div class="stat-box"><div class="stat-label">Today</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.today)}</div></div>
                <div class="stat-box"><div class="stat-label">Tasks Today</div><div class="stat-value">${data.history_stats.count_today}</div></div>
                <div class="stat-box"><div class="stat-label">This Month</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.this_month)}</div></div>
                <div class="stat-box"><div class="stat-label">All Time</div><div class="stat-value">${formatDDHHMMSS(data.history_stats.all_time)}</div></div>
                <div class="stat-box"><div class="stat-label">Total Tasks</div><div class="stat-value">${data.history_stats.count_all_time}</div></div>
                <div class="stat-box"><div class="stat-label">Service Uptime</div><div class="stat-value">${formatDDHHMMSS(data.uptime_sec)}</div></div>
            `;
}

function _renderHardwarePool(data) {
    const units = data.hardware_units || [];
    document.getElementById('hw-pool').innerHTML = units.map((unit) => _renderHardwareCard(unit, data)).join('');
}

function _hardwareUsageBadge(isUsed) {
    return {
        statusText: isUsed ? 'Used' : 'Not used',
        statusClass: isUsed ? 'status-used' : 'status-idle'
    };
}

function _hardwareEngineStatusBadge(rawValue) {
    const candidate = String(rawValue ?? '').trim();
    const placeholders = ['', 'unknown', 'none', 'null', 'undefined', 'resuming', 'n/a', 'na', 'not available'];
    const raw = placeholders.includes(candidate.toLowerCase()) ? 'ready' : candidate;
    const cssClass = raw.replace(/[^a-zA-Z0-9_-]/g, '').toLowerCase() || 'ready';
    return { raw, cssClass, safe: escapeHtml(raw) };
}

// "Inference" and "Vocal Isolation", not "Whisper" and "UVR". The old pair named two
// third-party MODELS at different granularities -- and both are configurable (ASR_MODEL,
// VOCAL_SEPARATION_MODEL), so a deployment running a non-Whisper model had a badge that was
// simply wrong. The stage each one performs does not change when the model does.
const HW_STAGE_LABELS = { asr: 'Inference', uvr: 'Vocal Isolation' };

function _executionChip(execution) {
    // Absent on an older payload; render nothing rather than an empty chip.
    if (!execution?.device) {
        return '';
    }
    const fallback = execution.fallback === true;
    // "CPU fallback" is the whole point of this chip: the card already names an
    // accelerator, so the fact worth surfacing is when the work did NOT land there.
    const text = fallback ? 'CPU fallback' : execution.device;
    const cssClass = fallback ? 'hw-exec hw-exec-fallback' : 'hw-exec';
    return `<span class="${cssClass}" title="${escapeHtml(_executionTitle(execution))}">${escapeHtml(text)}</span>`;
}

function _executionTitle(execution) {
    // "measured" separates a fact from a prediction: one was read off a loaded engine or
    // separator, the other is where the work will go once something loads.
    return execution.measured
        ? `Reported by the loaded engine: running on ${execution.device}`
        : `Resolved from configuration; nothing is loaded yet, so this is where it will run: ${execution.device}`;
}

function _engineRow(labelKey, status, execution) {
    const badge = _hardwareEngineStatusBadge(status);
    return `
                        <div class="hw-engine-row">
                            <span class="badge badge-${badge.cssClass} hw-engine-badge">${HW_STAGE_LABELS[labelKey]}: ${badge.safe}</span>
                            ${_executionChip(execution)}
                        </div>`;
}

// External cloud ASR providers (Groq, NVIDIA NIM, ...) ride along in hardware_units as
// display-only cards: no telemetry, no vocal isolation, just cascade state.
const CLOUD_STATUS_CLASSES = { ready: 'status-idle', busy: 'status-used', 'cooling down': 'status-used' };

function _cloudStatus(unit) {
    return String(unit.cloud_status || unit.whisper_status || 'ready');
}

function _cloudStatusText(status, cooldown) {
    if (status === 'cooling down' && cooldown > 0) {
        return `Cooling down (${Math.ceil(cooldown)}s)`;
    }
    return status.charAt(0).toUpperCase() + status.slice(1);
}

function _cloudCardStatus(unit) {
    const status = _cloudStatus(unit);
    const cooldown = Number(unit.cooldown_remaining_sec) || 0;
    return {
        status,
        statusClass: CLOUD_STATUS_CLASSES[status] || 'status-idle',
        statusText: _cloudStatusText(status, cooldown),
    };
}

function _cloudCardLabels(unit) {
    return {
        safeLabel: escapeHtml(unit.provider_label ?? unit.provider ?? 'Cloud'),
        safeModel: escapeHtml(unit.model || unit.name || ''),
    };
}

function _renderCloudCard(unit) {
    const { status, statusClass, statusText } = _cloudCardStatus(unit);
    const { safeLabel, safeModel } = _cloudCardLabels(unit);
    return `
                <div class="hw-card hw-card-cloud">
                    <div class="hw-card-title"><span class="material-icons-sharp" style="font-size:12px">cloud</span> CLOUD</div>
                    <div style="font-size: 11px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-bottom: 2px;" title="${safeLabel} · ${safeModel}">${safeLabel}</div>
                    <div style="font-size: 10px; opacity: 0.7; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-bottom: 2px;">${safeModel}</div>
                    <div class="hw-card-status ${statusClass}" style="margin-bottom: 6px;">${escapeHtml(statusText)}</div>
                    <div style="display: flex; flex-direction: column; gap: 4px; align-items: flex-start;">
${_engineRow('asr', status, unit.asr_execution)}
                    </div>
                </div>
            `;
}

function _renderHardwareCard(unit, data) {
    if (unit.is_cloud) {
        return _renderCloudCard(unit);
    }
    const usage = _resolveHardwareUsage(unit, data);
    const { statusText, statusClass } = _hardwareUsageBadge(usage.isUsed);
    const safeType = escapeHtml(unit.type ?? 'Unknown');
    const safeName = escapeHtml(unit.name ?? 'Unnamed Unit');
    return `
                <div class="hw-card">
                    <div class="hw-card-title"><span class="material-icons-sharp" style="font-size:12px">${usage.icon}</span> ${safeType}</div>
                    <div style="font-size: 11px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-bottom: 2px;">${safeName}</div>
                    <div class="hw-card-status ${statusClass}" style="margin-bottom: 6px;">${statusText}</div>
                    <div style="display: flex; flex-direction: column; gap: 4px; align-items: flex-start;">
${_engineRow('asr', unit.whisper_status, unit.asr_execution)}
${_engineRow('uvr', unit.uvr_status, unit.uvr_execution)}
                    </div>
                </div>
            `;
}

function _resolveHardwareUsage(unit, data) {
    const telemetry = data.telemetry || {};
    const tasks = data.tasks || [];
    // A cloud-engine unit's slot is held while a cloud provider does the ASR, so the task
    // alone does not mean this card is working: trust the backend's per-stage attribution.
    const usedFromTask = unit.cloud_offloaded
        ? _isOffloadedUnitBusy(unit)
        : _isUnitUsedByActiveTask(unit.id, tasks);
    const usedWithUtil = _applyHardwareUtil(usedFromTask, unit.id, telemetry);
    const kind = _hardwareKind(unit);
    return _hardwareKindVisual(kind, unit, usedWithUtil, telemetry, tasks);
}

function _isUnitUsedByActiveTask(unitId, tasks) {
    return tasks.some((task) => String(task.unit_id) === String(unitId) && task.status === 'active');
}

function _isOffloadedUnitBusy(unit) {
    return unit.whisper_status === 'busy' || unit.uvr_status === 'busy';
}

function _applyHardwareUtil(isUsed, unitId, telemetry) {
    if (telemetry.hardware_util?.[unitId] !== undefined && !isUsed) {
        return telemetry.hardware_util[unitId] > 0;
    }
    return isUsed;
}

function _hardwareKind(unit) {
    const fixedKinds = {
        NPU: 'npu',
        CPU: 'cpu',
        CUDA: 'cuda',
        AMD: 'amd'
    };
    if (fixedKinds[unit.type]) {
        return fixedKinds[unit.type];
    }
    return _gpuOrOtherHardwareKind(unit);
}

function _gpuOrOtherHardwareKind(unit) {
    if (unit.type !== 'GPU') {
        return 'other';
    }
    return _isNvidiaGpu(unit) ? 'cuda' : 'intel-gpu';
}

function _isNvidiaGpu(unit) {
    return String(unit.name || '').includes('NVIDIA');
}

const _HARDWARE_KIND_VISUAL_BUILDERS = {
    'intel-gpu': (unit, isUsed, telemetry) => _intelGpuVisual(isUsed, telemetry),
    npu: (unit, isUsed, telemetry) => _npuVisual(isUsed, telemetry),
    cuda: (unit, isUsed, telemetry) => _cudaVisual(unit, isUsed, telemetry),
    amd: (unit, isUsed, telemetry) => _amdVisual(isUsed, telemetry),
    cpu: (unit, isUsed, telemetry, tasks) => _cpuVisual(isUsed, tasks)
};

function _hardwareKindVisual(kind, unit, isUsed, telemetry, tasks) {
    const builder = _HARDWARE_KIND_VISUAL_BUILDERS[kind];
    return builder ? builder(unit, isUsed, telemetry, tasks) : { icon: 'memory', isUsed };
}

function _amdVisual(isUsed, telemetry) {
    return { icon: 'bolt', isUsed };
}

function _intelGpuVisual(isUsed, telemetry) {
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? (telemetry.intel_gpu_load || 0) > 0 : isUsed;
    return { icon: 'developer_board', isUsed: inferredUsed };
}

function _npuVisual(isUsed, telemetry) {
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? (telemetry.npu_load || 0) > 0 : isUsed;
    return { icon: 'psychology_alt', isUsed: inferredUsed };
}

function _cudaVisual(unit, isUsed, telemetry) {
    const idx = Number.parseInt(String(unit.id || '').split(':')[1] || 0, 10);
    const inferredUsed = !isUsed && telemetry.hardware_util === undefined ? _isCudaUtilUsed(telemetry, idx) : isUsed;
    return { icon: 'rocket_launch', isUsed: inferredUsed };
}

function _isCudaUtilUsed(telemetry, idx) {
    if (!telemetry.nvidia?.[idx]) {
        return false;
    }
    return telemetry.nvidia[idx].util > 0;
}

function _cpuVisual(isUsed, tasks) {
    const inferredUsed = isUsed ? true : tasks.some((task) => task.unit_id === 'CPU' && task.status === 'active');
    return { icon: 'settings_input_component', isUsed: inferredUsed };
}

function _renderLastUpdate() {
    document.getElementById('last-update').innerText = `Updated: ${new Date().toLocaleTimeString()}`;
}
