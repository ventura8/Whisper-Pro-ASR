function activateTabOnKey(event, tab) {
    // The tabs are divs, so they get none of a button's built-in keyboard behaviour.
    // Enter and Space are what a button responds to; without this the dashboard's whole
    // navigation is unreachable without a mouse.
    if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        showTab(tab);
    }
}

function showTab(tab) {
    globalThis.currentTab = tab;
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.getElementById(`tab-${tab}`).classList.add('active');
    ['active', 'history', 'analytics', 'charts', 'settings'].forEach(s => {
        document.getElementById(`${s}-section`).style.display = (s === tab ? 'block' : 'none');
    });

    if (tab === 'charts') {
        // Clear cached chart state to force redraw when section becomes visible.
        for (let id in lastChartStates) {
            lastChartStates[id].rangeMs = null;
            lastChartStates[id].theme = null;
        }
        renderCharts();
        setTimeout(() => {
            window.dispatchEvent(new Event('resize'));
        }, 50);
    }
    if (tab === 'history') {
        fetch('/history', { headers: getAuthHeaders() })
            .then(res => res.json())
            .then(data => {
                globalThis.fullTaskHistory = data || [];
                renderHistory();
            })
            .catch(e => console.warn('[Dashboard] History fetch failed:', e));
    }
    if (tab === 'settings') {
        loadDashboardApiKeys();
        // Handles its own errors; the returned promise is deliberately not awaited.
        void loadRetentionSettings();
    }
}

function handleToggle(id, isOpen, detailsEl) {
    if (isOpen) {
        expandedElements.add(id);
        setTimeout(() => {
            const taskCard = detailsEl ? detailsEl.closest('.task-card') : null;
            if (!taskCard) {
                return;
            }
            const el = taskCard.querySelector('.log-buffer, .live-text-box');
            if (el) {
                el.scrollTop = el.scrollHeight;
            }
        }, 50);
    } else {
        expandedElements.delete(id);
    }
}

function bindToggleHandlers(root = document) {
    root.querySelectorAll('details.js-toggle').forEach((detailsEl) => {
        if (detailsEl.dataset.toggleBound === '1') {
            return;
        }
        detailsEl.dataset.toggleBound = '1';
        detailsEl.addEventListener('toggle', () => {
            const toggleId = detailsEl.dataset.toggleId;
            if (!toggleId) {
                return;
            }
            handleToggle(toggleId, detailsEl.open, detailsEl);
        });
    });
}

function startRefreshInterval() {
    if (typeof refreshTimer !== 'undefined' && refreshTimer) {
        clearInterval(refreshTimer);
        globalThis.refreshTimer = null;
    }
    if (refreshEnabled && typeof currentRefreshInterval !== 'undefined') {
        globalThis.refreshTimer = setInterval(updateStats, currentRefreshInterval);
    }
}

function changeRefreshInterval(val) {
    globalThis.currentRefreshInterval = Number.parseInt(val, 10);
    startRefreshInterval();
    renderCharts();
}

function handleTelemetryPurgeSuccess() {
    alert('Telemetry history purged successfully.');
    globalThis.rollingTelemetryBuffer = [];
    if (typeof globalThis.resetTelemetryChartsAndStats === 'function') {
        globalThis.resetTelemetryChartsAndStats();
    }
    renderCharts();
}

function onAdminApiKeyChanged() {
    // On a fresh page load the admin key is empty, so the settings-tab GET made
    // by showTab('settings') 401s and the sliders keep their HTML-default values
    // -- silently entering the key afterward never re-fetches, so Save could
    // overwrite real server settings with those defaults. Re-load once a key is
    // actually entered (loadRetentionSettings's own userEdited guard still
    // protects any slider the user is already mid-editing).
    persistDashboardApiKeys();
    void loadRetentionSettings();
}

// Bumped after each successful save, so a settings GET that started before the save
// cannot put the switch back to the value it read before the save.
let _crashReportingGeneration = 0;

async function loadRetentionSettings() {
    const generation = _crashReportingGeneration;
    try {
        const response = await fetch('/system/settings', { headers: getAuthHeaders(null, true) });
        if (!response.ok) {
            return;
        }
        const data = await response.json();
        _applyRetentionSlider('retention-range', 'retention-label', data.TELEMETRY_RETENTION_HOURS, 'h');
        _applyRetentionSlider('log-retention-range', 'log-retention-label', data.LOG_RETENTION_DAYS, 'd');
        if (generation === _crashReportingGeneration) {
            _applyCrashReportingSwitch(data.CRASH_REPORTING);
        }
    } catch (e) {
        // Best-effort rehydrate; leave HTML defaults if the GET fails.
    }
}

function _shouldSkipRetentionHydration(range, value) {
    if (value === undefined || value === null) {
        return true;
    }
    return !range || range.dataset.userEdited === '1';
}

function _applyRetentionSlider(rangeId, labelId, value, suffix) {
    const range = document.getElementById(rangeId);
    if (_shouldSkipRetentionHydration(range, value)) {
        return;
    }
    range.value = String(value);
    const label = document.getElementById(labelId);
    if (label) {
        label.textContent = `${range.value}${suffix}`;
    }
}

function _applyCrashReportingSwitch(state) {
    const toggle = document.getElementById('crash-reporting-switch');
    if (!toggle || !state) {
        return;
    }
    // The server lock always wins, even over an edit made while settings were loading.
    toggle.disabled = Boolean(state.locked);
    if (state.locked) {
        toggle.checked = false;
        delete toggle.dataset.userEdited;
        document.getElementById('crash-reporting-hint').textContent =
            'Turned off by SENTRY_ENABLED=false in the server environment.';
        return;
    }
    if (toggle.dataset.userEdited !== '1') {
        toggle.checked = Boolean(state.enabled);
    }
}

function _markCrashReportingSaved(payload) {
    // Keep the edit marker if the switch changed again while the save was in flight.
    const toggle = document.getElementById('crash-reporting-switch');
    if ('crash_reporting_enabled' in payload) {
        _crashReportingGeneration += 1;
    }
    if (toggle && 'crash_reporting_enabled' in payload && toggle.checked === payload.crash_reporting_enabled) {
        delete toggle.dataset.userEdited;
    }
}

function _crashReportingPayload() {
    const toggle = document.getElementById('crash-reporting-switch');
    if (!toggle || toggle.disabled || toggle.dataset.userEdited !== '1') {
        return {};
    }
    return { crash_reporting_enabled: toggle.checked };
}

async function saveSettings() {
    persistDashboardApiKeys();
    const telemetryHours = document.getElementById('retention-range').value;
    const logDays = document.getElementById('log-retention-range').value;
    const crashPayload = _crashReportingPayload();
    try {
        const response = await fetch('/system/settings', {
            method: 'POST',
            headers: getAuthHeaders('application/json', true),
            body: JSON.stringify({
                telemetry_retention_hours: Number.parseInt(telemetryHours, 10),
                log_retention_days: Number.parseInt(logDays, 10),
                ...crashPayload
            })
        });
        if (!response.ok) {
            throw new Error(`Failed to save settings (${response.status})`);
        }
        _markCrashReportingSaved(crashPayload);
        alert('Configuration saved!');
    } catch (e) { alert('Failed to save settings: ' + e); }
}

async function clearTaskHistory() {
    if (!confirm('Are you sure you want to permanently clear all task history? This cannot be undone.')) {
        return;
    }
    try {
        const res = await fetch('/system/history/clear', {
            method: 'POST',
            headers: getAuthHeaders(null, true)
        });
        if (res.ok) {
            alert('Task history purged successfully.');
            globalThis.fullTaskHistory = [];
            renderHistory();
        } else {
            alert('Failed to clear task history.');
        }
    } catch (e) { alert('Error: ' + e); }
}

async function clearTelemetryMetrics() {
    if (!confirm('Are you sure you want to permanently clear all telemetry metrics? This cannot be undone.')) {
        return;
    }
    try {
        const res = await fetch('/system/telemetry/clear', {
            method: 'POST',
            headers: getAuthHeaders(null, true)
        });
        if (res.ok) {
            handleTelemetryPurgeSuccess();
        } else {
            alert('Failed to clear telemetry metrics.');
        }
    } catch (e) { alert('Error: ' + e); }
}

window.onload = () => {
    loadDashboardApiKeys();
    // updateStats catches its own failures; nothing to await at load time.
    void updateStats();
    startRefreshInterval();
    showTab('active');
    bindToggleHandlers();
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
            if (currentTab === 'charts') {
                renderCharts();
            }
        });
    }
};