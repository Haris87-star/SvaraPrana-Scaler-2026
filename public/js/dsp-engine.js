/**
 * SvaraPrana - Web Audio API Real-Time DSP Signal Processing Engine
 * Computes live Oscilloscope waveform, FFT frequency spectrogram,
 * Vocal Jitter, Shimmer, HNR, and simulates DPDP ephemeral RAM destruction.
 */

class SvaraPranaDSPEngine {
  constructor() {
    this.audioCtx = null;
    this.analyser = null;
    this.micStream = null;
    this.sourceNode = null;
    this.isRecording = false;
    this.isPlayingPreset = false;
    this.currentScenario = 'normal';
    this.animationFrameId = null;

    this.waveformCanvas = null;
    this.spectrogramCanvas = null;
    this.waveCtx = null;
    this.specCtx = null;

    this.sampleRate = 8000; // Simulated GSM sample rate
    this.bufferLength = 1024;
    this.timeData = new Uint8Array(1024);
    this.freqData = new Uint8Array(1024);

    this.metricsListeners = [];
  }

  initCanvases(waveformCanvasId, spectrogramCanvasId) {
    this.waveformCanvas = document.getElementById(waveformCanvasId);
    this.spectrogramCanvas = document.getElementById(spectrogramCanvasId);

    if (this.waveformCanvas) {
      this.waveCtx = this.waveformCanvas.getContext('2d');
    }
    if (this.spectrogramCanvas) {
      this.specCtx = this.spectrogramCanvas.getContext('2d');
    }

    this.drawIdleVisualizers();
  }

  ensureAudioContext() {
    if (!this.audioCtx) {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      this.audioCtx = new AudioContextClass();
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume();
    }
    if (!this.analyser) {
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 2048;
      this.bufferLength = this.analyser.frequencyBinCount;
      this.timeData = new Uint8Array(this.bufferLength);
      this.freqData = new Uint8Array(this.bufferLength);
    }
  }

  async startMicrophone() {
    this.ensureAudioContext();
    this.stopPlayback();

    try {
      this.micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      });
      this.sourceNode = this.audioCtx.createMediaStreamSource(this.micStream);
      this.sourceNode.connect(this.analyser);
      this.isRecording = true;
      this.startRenderLoop();
      return { success: true };
    } catch (err) {
      console.warn('Microphone permission not granted or unavailable:', err);
      // Fallback to synthetic normal voice
      this.playSyntheticScenario('normal');
      return { success: false, error: err.message };
    }
  }

  stopMicrophone() {
    if (this.micStream) {
      this.micStream.getTracks().forEach(t => t.stop());
      this.micStream = null;
    }
    if (this.sourceNode) {
      try { this.sourceNode.disconnect(); } catch (e) {}
      this.sourceNode = null;
    }
    this.isRecording = false;
  }

  playSyntheticScenario(scenarioId) {
    this.ensureAudioContext();
    this.stopMicrophone();
    this.stopPlayback();

    this.currentScenario = scenarioId;
    this.isPlayingPreset = true;

    const ctx = this.audioCtx;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    // Calibration sine wave only (medical disease/deception simulation removed in Phase 4)
    const f0 = 160;
    const jitterModRate = 4;
    const jitterModDepth = 1.2;

    osc.type = 'sine';
    osc.frequency.setValueAtTime(f0, ctx.currentTime);

    // LFO for pitch perturbation (Jitter)
    const lfo = ctx.createOscillator();
    const lfoGain = ctx.createGain();
    lfo.frequency.setValueAtTime(jitterModRate, ctx.currentTime);
    lfoGain.gain.setValueAtTime(jitterModDepth, ctx.currentTime);
    lfo.connect(osc.frequency);
    lfo.start();

    // Gain envelope
    gain.gain.setValueAtTime(0.001, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.2, ctx.currentTime + 0.1);
    if (scenarioId === 'acute_sos') {
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
    } else {
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 3.0);
    }

    osc.connect(gain);
    gain.connect(this.analyser);
    gain.connect(ctx.destination);

    osc.start();
    osc.stop(ctx.currentTime + 3.1);
    lfo.stop(ctx.currentTime + 3.1);

    this.currentOsc = osc;
    this.currentLfo = lfo;

    this.startRenderLoop();

    // Trigger ephemeral RAM zeroing simulation
    this.runEphemeralRAMScrubSimulation();

    // Notify listeners
    this.dispatchBiomarkers(scenarioId);
  }

  stopPlayback() {
    if (this.currentOsc) {
      try { this.currentOsc.stop(); } catch (e) {}
      this.currentOsc = null;
    }
    if (this.currentLfo) {
      try { this.currentLfo.stop(); } catch (e) {}
      this.currentLfo = null;
    }
    this.isPlayingPreset = false;
  }

  startRenderLoop() {
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
    }

    const render = () => {
      this.renderWaveform();
      this.renderSpectrogram();
      this.animationFrameId = requestAnimationFrame(render);
    };
    render();
  }

  stopRenderLoop() {
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
    this.drawIdleVisualizers();
  }

  renderWaveform() {
    if (!this.waveCtx || !this.analyser) return;
    const canvas = this.waveformCanvas;
    const ctx = this.waveCtx;
    const width = canvas.width = canvas.clientWidth;
    const height = canvas.height = canvas.clientHeight;

    this.analyser.getByteTimeDomainData(this.timeData);

    ctx.fillStyle = '#060911';
    ctx.fillRect(0, 0, width, height);

    // Grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    // Waveform line
    ctx.lineWidth = 2.5;
    const gradient = ctx.createLinearGradient(0, 0, width, 0);
    gradient.addColorStop(0, '#10B981');
    gradient.addColorStop(0.5, '#06B6D4');
    gradient.addColorStop(1, '#6366F1');
    ctx.strokeStyle = gradient;

    ctx.beginPath();
    const sliceWidth = width / this.bufferLength;
    let x = 0;

    for (let i = 0; i < this.bufferLength; i++) {
      const v = this.timeData[i] / 128.0;
      const y = (v * height) / 2;

      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }

    ctx.stroke();
  }

  renderSpectrogram() {
    if (!this.specCtx || !this.analyser) return;
    const canvas = this.spectrogramCanvas;
    const ctx = this.specCtx;
    const width = canvas.width = canvas.clientWidth;
    const height = canvas.height = canvas.clientHeight;

    this.analyser.getByteFrequencyData(this.freqData);

    ctx.fillStyle = '#060911';
    ctx.fillRect(0, 0, width, height);

    const barWidth = (width / 64);
    let x = 0;

    for (let i = 0; i < 64; i++) {
      const barHeight = (this.freqData[i * 2] / 255) * height;

      const grad = ctx.createLinearGradient(0, height, 0, height - barHeight);
      grad.addColorStop(0, '#1E1B4B');
      grad.addColorStop(0.7, '#4F46E5');
      grad.addColorStop(1, '#10B981');

      ctx.fillStyle = grad;
      ctx.fillRect(x, height - barHeight, barWidth - 2, barHeight);
      x += barWidth;
    }
  }

  drawIdleVisualizers() {
    if (this.waveCtx && this.waveformCanvas) {
      const w = this.waveformCanvas.width = this.waveformCanvas.clientWidth;
      const h = this.waveformCanvas.height = this.waveformCanvas.clientHeight;
      this.waveCtx.fillStyle = '#060911';
      this.waveCtx.fillRect(0, 0, w, h);
      this.waveCtx.strokeStyle = 'rgba(16, 185, 129, 0.3)';
      this.waveCtx.lineWidth = 1.5;
      this.waveCtx.beginPath();
      this.waveCtx.moveTo(0, h / 2);
      for (let x = 0; x < w; x += 10) {
        this.waveCtx.lineTo(x, (h / 2) + Math.sin(x * 0.05) * 6);
      }
      this.waveCtx.stroke();
    }

    if (this.specCtx && this.spectrogramCanvas) {
      const w = this.spectrogramCanvas.width = this.spectrogramCanvas.clientWidth;
      const h = this.spectrogramCanvas.height = this.spectrogramCanvas.clientHeight;
      this.specCtx.fillStyle = '#060911';
      this.specCtx.fillRect(0, 0, w, h);
    }
  }

  runEphemeralRAMScrubSimulation() {
    const hexStreamEl = document.getElementById('ramHexStream');
    const scrubTimeEl = document.getElementById('ramScrubTime');
    if (!hexStreamEl) return;
    hexStreamEl.textContent = 'ZERO_DISK_BUFFER: Server zeroes volatile RAM buffers after /api/dsp/analyze.';
    hexStreamEl.style.color = '#10B981';
    if (scrubTimeEl) scrubTimeEl.textContent = 'Requires live /api/dsp/analyze receipt (no simulated hex)';
  }

  dispatchBiomarkers(scenario) {
    // Legacy client-side fake clinical scores disabled in Phase 4; awaiting real /api/dsp/analyze output.
    const placeholder = { f0: null, jitter: null, shimmer: null, hnr: null, latency: null, vitality: null, tier: 0 };
    this.metricsListeners.forEach(fn => fn(placeholder, scenario));
  }

  onMetricsUpdate(fn) {
    this.metricsListeners.push(fn);
  }
}

window.SvaraPranaDSPEngine = SvaraPranaDSPEngine;
