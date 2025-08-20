import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav
from scipy.signal import hilbert, lfilter
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import base64
from scipy import signal
import os
from audio_recorder_streamlit import audio_recorder

st.set_page_config(
    page_title="Audio Modulation & Filtering App",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #0D47A1;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .section {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .results-container {
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-top: 1rem;
    }
    .stButton>button {
        background-color: #1E88E5;
        color: white;
    }
    .stButton>button:hover {
        background-color: #0D47A1;
        color: white;
    }
    .audio-player {
        width: 100%;
        margin-bottom: 0.5rem;
    }
    .download-link {
        text-decoration: none;
        color: #1E88E5;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>Audio Modulation & Adaptive Filtering</h1>", unsafe_allow_html=True)

def create_download_link(data, filename, text):
    wav_bytes = io.BytesIO()
    wav.write(wav_bytes, int(data[0]), data[1].astype(np.float32))
    wav_bytes.seek(0)
    b64 = base64.b64encode(wav_bytes.read()).decode()
    href = f'<a class="download-link" href="data:audio/wav;base64,{b64}" download="{filename}">{text}</a>'
    return href

def generate_audio_player(sample_rate, data, label="Audio"):
    wav_bytes = io.BytesIO()
    wav.write(wav_bytes, int(sample_rate), data.astype(np.float32))
    wav_bytes.seek(0)
    b64 = base64.b64encode(wav_bytes.read()).decode()
    audio_html = f'''
    <div style="margin-bottom: 1rem;">
        <p style="margin-bottom: 0.5rem; font-weight: bold;">{label}</p>
        <audio class="audio-player" controls>
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
            Your browser does not support the audio element.
        </audio>
    </div>
    '''
    return audio_html

def myLMS(d, x, mu, M):
    N = len(d)
    w = np.zeros((M, N))
    y = np.zeros(N)
    e = np.zeros(N)
    w1 = np.zeros(M)
    
    for n in range(N):
        xn = x[n:n+M] if n+M <= len(x) else np.pad(x[n:], (0, n+M-len(x)))
        y[n] = np.dot(w1, xn)
        e[n] = d[n] - y[n]
        w1 = w1 + mu * e[n] * xn
        w[:, n] = w1
        
    return e, y, w

def myNLMS(d, x, mu, M, a):
    N = len(d)
    w = np.zeros((M, N))
    y = np.zeros(N)
    e = np.zeros(N)
    w1 = np.zeros(M)
    
    for n in range(N):
        xn = x[n:n+M] if n+M <= len(x) else np.pad(x[n:], (0, n+M-len(x)))
        y[n] = np.dot(w1, xn)
        k = mu / (a + np.dot(xn, xn))
        e[n] = d[n] - y[n]
        w1 = w1 + k * e[n] * xn
        w[:, n] = w1
        
    return e, y, w

def myRLS(d, x, lambda_val, M):
    N = len(d)
    delta = 1e-2
    P = np.eye(M) / delta
    w1 = np.zeros(M)
    y = np.zeros(N)
    e = np.zeros(N)
    w = np.zeros((M, N))
    
    for n in range(N):
        xn = x[n:n+M] if n+M <= len(x) else np.pad(x[n:], (0, n+M-len(x)))
        K = np.dot(P, xn) / (lambda_val + np.dot(np.dot(xn, P), xn))
        y[n] = np.dot(w1, xn)
        e[n] = d[n] - y[n]
        w1 = w1 + K * e[n]
        P = (P - np.outer(K, np.dot(xn, P))) / lambda_val
        w[:, n] = w1
        
    return e, y, w

st.sidebar.markdown("## Audio Input")
input_option = st.sidebar.radio("Choose input method:", ["Upload File", "Record Audio"])

if input_option == "Upload File":
    uploaded_file = st.sidebar.file_uploader("Choose an audio file", type=["wav"])
    audio_data = None
    fs = None
    if uploaded_file is not None:
        fs, audio_data = wav.read(uploaded_file)
        
        if len(audio_data.shape) > 1 and audio_data.shape[1] > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        audio_data = audio_data.astype(np.float32)
else:
    st.sidebar.markdown("#### 🎙️ The recorder will appear below in the main area.")

    st.markdown("### 🎙️ Record Your Audio")
    audio_bytes = audio_recorder()

    audio_data = None
    fs = None

    if audio_bytes:
        try:
            temp_file = io.BytesIO(audio_bytes)
            fs, audio_data = wav.read(temp_file)

            if len(audio_data.shape) > 1 and audio_data.shape[1] > 1:
                audio_data = np.mean(audio_data, axis=1)

            audio_data = audio_data.astype(np.float32)

            st.success("✅ Audio recorded successfully!")
            st.audio(audio_bytes, format="audio/wav")

        except Exception as e:
            st.error(f"❌ Error processing recorded audio: {e}")
    else:
        st.info("Click the microphone button above to start recording.")
    
    audio_data = None
    fs = None
    
    if audio_bytes:
        try:
            temp_file = io.BytesIO(audio_bytes)
            fs, audio_data = wav.read(temp_file)
            
            if len(audio_data.shape) > 1 and audio_data.shape[1] > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            audio_data = audio_data.astype(np.float32)
            
            st.sidebar.success("Audio recorded successfully!")
            
            st.sidebar.audio(audio_bytes, format="audio/wav")
        except Exception as e:
            st.sidebar.error(f"Error processing recorded audio: {e}")
    else:
        st.sidebar.info("Record your audio by clicking the microphone button above.")

default_M = 8
default_mu = 0.01
default_a = 1e-3
default_lambda = 0.99
default_fc = 10000

st.sidebar.markdown("## Filter Parameters")
M = st.sidebar.slider("Filter Order (M)", 4, 16, default_M, 1, 
                    help="The order of the adaptive filter. Higher values may improve filtering at the cost of computational complexity.")
mu = st.sidebar.slider("Step Size (μ)", 0.0005, 0.1, default_mu, 0.001, 
                    help="Controls how quickly the LMS algorithm adapts. Higher values can lead to faster convergence but possible instability.")
a = st.sidebar.slider("NLMS Stability Parameter (a)", 5e-4, 1.5e-3, default_a, 1e-4, 
                    format="%.4f", help="Prevents division by zero in the NLMS algorithm and affects stability.")
lambda_val = st.sidebar.slider("RLS Forgetting Factor (λ)", 0.95, 1.0, default_lambda, 0.01, 
                            format="%.2f", help="Controls how much the RLS algorithm forgets past samples. Values closer to 1 mean slower forgetting.")

st.sidebar.markdown("## Modulation Settings")
fc = st.sidebar.slider("Carrier Frequency (Hz)", 5000, 15000, default_fc, 1000, 
                    help="The frequency of the carrier signal used for modulation.")
mod_type = st.sidebar.selectbox("Modulation Type", ["AM", "DSBSC", "VSB"], 
                            help="AM: Amplitude Modulation, DSBSC: Double Sideband Suppressed Carrier, VSB: Vestigial Sideband")
noise_type = st.sidebar.selectbox("Noise Type", ["awgn", "colored"], 
                                help="AWGN: Additive White Gaussian Noise, Colored: Noise with frequency-dependent properties")
noise_level = st.sidebar.slider("Noise Level", 0.01, 0.1, 0.05, 0.01, 
                            help="The amplitude of the noise relative to the signal.")

process_button = st.sidebar.button("Process Audio", type="primary")

main_container = st.container()
col_settings, col_results = st.columns([1, 3])

with col_settings:
    st.markdown("<h3 class='sub-header'>Selected Settings</h3>", unsafe_allow_html=True)
    settings_df = pd.DataFrame({
        'Parameter': ['Filter Order', 'Step Size', 'NLMS Parameter', 'RLS Forgetting Factor', 
                    'Carrier Frequency', 'Modulation', 'Noise Type', 'Noise Level'],
        'Value': [M, mu, a, lambda_val, fc, mod_type, noise_type, noise_level]
    })
    st.dataframe(settings_df, hide_index=True)

def process_audio(clean, fs):
    clean = clean / np.max(np.abs(clean))
    t = np.arange(len(clean)) / fs
    
    carrier = np.cos(2 * np.pi * fc * t)
    
    if mod_type == 'AM':
        modulated = (1 + clean) * carrier
    elif mod_type == 'DSBSC':
        modulated = clean * carrier
    else:
        modulated = (1 + 0.5 * clean) * carrier
    
    if noise_type == 'awgn':
        noisy = modulated + noise_level * np.random.randn(len(modulated))
    else:
        w = np.random.randn(len(modulated))
        b = np.array([1, 0.5])
        a_filt = np.array([1])
        colored = lfilter(b, a_filt, w)
        noisy = modulated + noise_level * colored
    
    if mod_type == 'AM':
        demod = np.abs(hilbert(noisy)) - 1
    else:
        demod = 2 * noisy * carrier
    
    demod = demod.flatten()
    demod = demod - np.mean(demod)
    demod = demod / np.max(np.abs(demod))
    
    x_full = np.concatenate((np.zeros(M), demod))
    
    _, yL, _ = myLMS(clean, x_full, mu, M)
    _, yN, _ = myNLMS(clean, x_full, mu, M, a)
    _, yR, _ = myRLS(clean, x_full, lambda_val, M)
    
    snrL = 10 * np.log10(np.sum(clean**2) / np.sum((clean - yL)**2))
    snrN = 10 * np.log10(np.sum(clean**2) / np.sum((clean - yN)**2))
    snrR = 10 * np.log10(np.sum(clean**2) / np.sum((clean - yR)**2))
    
    frame_step = 1000
    max_len = min(len(clean), len(yL), len(yN), len(yR))
    frame_indices = np.arange(frame_step, max_len + 1, frame_step)
    
    snr_cum = np.zeros((len(frame_indices), 3))
    outputs = [yL, yN, yR]
    
    for k in range(3):
        for i, idx in enumerate(frame_indices):
            snr_cum[i, k] = 10 * np.log10(np.sum(clean[:idx]**2) / 
                                         (np.sum((clean[:idx] - outputs[k][:idx])**2) + 1e-10))
    
    return {
        'clean': clean,
        'modulated': modulated,
        'noisy': noisy,
        'demod': demod,
        'yL': yL,
        'yN': yN,
        'yR': yR,
        'snrL': snrL,
        'snrN': snrN,
        'snrR': snrR,
        'frame_indices': frame_indices,
        'snr_cum': snr_cum
    }

if audio_data is not None:
    if process_button:
        with st.spinner('Processing audio...'):
            results = process_audio(audio_data, fs)
            
            with col_results:
                st.markdown("<h3 class='sub-header'>SNR Results</h3>", unsafe_allow_html=True)
                
                snr_df = pd.DataFrame({
                    'Filter': ['LMS', 'NLMS', 'RLS'],
                    'SNR (dB)': [results['snrL'], results['snrN'], results['snrR']]
                })
                st.dataframe(snr_df, hide_index=True)
                
                fig_bar = px.bar(
                    snr_df, 
                    x='Filter', 
                    y='SNR (dB)',
                    title=f'SNR Comparison: {mod_type} + {noise_type}',
                    color='Filter',
                    color_discrete_sequence=['#1E88E5', '#43A047', '#E53935']
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                
                fig_cum = go.Figure()
                method_names = ['LMS', 'NLMS', 'RLS']
                colors = ['#E53935', '#43A047', '#1E88E5']
                
                for i, method in enumerate(method_names):
                    fig_cum.add_trace(go.Scatter(
                        x=results['frame_indices'],
                        y=results['snr_cum'][:, i],
                        mode='lines',
                        name=method,
                        line=dict(color=colors[i], width=2)
                    ))
                
                fig_cum.update_layout(
                    title=f'Cumulative SNR vs Frame: {mod_type} + {noise_type}',
                    xaxis_title='Sample Index',
                    yaxis_title='Cumulative SNR (dB)',
                    legend=dict(
                        yanchor="bottom",
                        y=0.01,
                        xanchor="right",
                        x=0.99
                    )
                )
                st.plotly_chart(fig_cum, use_container_width=True)
            
            st.markdown("<h3 class='sub-header'>Signal Visualizations</h3>", unsafe_allow_html=True)
            
            tabs = st.tabs(["Time Domain", "Frequency Domain", "Audio Players"])
            
            with tabs[0]:
                fig_time = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=("Input Signal", "Filtered Output Signals"),
                    vertical_spacing=0.1,
                    row_heights=[0.4, 0.6]
                )
                
                t_plot = np.arange(len(results['clean'])) / fs
                
                fig_time.add_trace(
                    go.Scatter(x=t_plot, y=results['clean'], name="Original Input"),
                    row=1, col=1
                )
                
                valid_len = min(len(t_plot), len(results['yL']), len(results['yN']), len(results['yR']))
                valid_t = t_plot[:valid_len]
                
                fig_time.add_trace(
                    go.Scatter(x=valid_t, y=results['yL'][:valid_len], name="LMS", line=dict(color='#E53935')),
                    row=2, col=1
                )
                
                fig_time.add_trace(
                    go.Scatter(x=valid_t, y=results['yN'][:valid_len], name="NLMS", line=dict(color='#43A047')),
                    row=2, col=1
                )
                
                fig_time.add_trace(
                    go.Scatter(x=valid_t, y=results['yR'][:valid_len], name="RLS", line=dict(color='#1E88E5')),
                    row=2, col=1
                )
                
                fig_time.update_layout(
                    height=700, 
                    title_text="Time Domain Signals",
                    hovermode="x unified"
                )
                
                fig_time.update_xaxes(title_text="Time (s)", row=2, col=1)
                fig_time.update_yaxes(title_text="Amplitude", row=1, col=1)
                fig_time.update_yaxes(title_text="Amplitude", row=2, col=1)
                
                fig_time.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.1, row=1, col=1)
                fig_time.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.1, row=2, col=1)
                
                st.plotly_chart(fig_time, use_container_width=True)
            
            with tabs[1]:
                fig_freq = make_subplots(
                    rows=5, cols=1,
                    subplot_titles=("Original Signal Spectrum", "Modulated Signal Spectrum", 
                                   "Noisy Signal Spectrum", "Demodulated Signal Spectrum", 
                                   "Filtered Signals Spectrum"),
                    vertical_spacing=0.05
                )
                
                def plot_spectrum(signal_data, row, name, color=None):
                    n = len(signal_data)
                    yf = np.fft.fft(signal_data)
                    xf = np.fft.fftfreq(n, 1/fs)
                    
                    idx = np.argsort(xf)
                    xf_sorted = xf[idx]
                    yf_sorted = yf[idx]
                    
                    trace = go.Scatter(
                        x=xf_sorted, 
                        y=20*np.log10(np.abs(yf_sorted) + 1e-10),
                        name=name
                    )
                    
                    if color:
                        trace.line = dict(color=color)
                        
                    fig_freq.add_trace(trace, row=row, col=1)
                
                plot_spectrum(results['clean'], 1, "Original")
                plot_spectrum(results['modulated'], 2, "Modulated")
                plot_spectrum(results['noisy'], 3, "Noisy")
                plot_spectrum(results['demod'], 4, "Demodulated")
                
                plot_spectrum(results['yL'], 5, "LMS", '#E53935')
                plot_spectrum(results['yN'], 5, "NLMS", '#43A047')
                plot_spectrum(results['yR'], 5, "RLS", '#1E88E5')
                
                fig_freq.update_layout(height=1200, title_text="Frequency Domain Signals")
                fig_freq.update_xaxes(title_text="Frequency (Hz)", row=5, col=1)
                
                for i in range(1, 6):
                    fig_freq.update_yaxes(title_text="Magnitude (dB)", row=i, col=1)
                    fig_freq.update_xaxes(zeroline=True, zerolinewidth=1, zerolinecolor='gray')
                    max_freq = min(fs/2, 20000)
                    fig_freq.update_xaxes(range=[-max_freq, max_freq], row=i, col=1)
                
                st.plotly_chart(fig_freq, use_container_width=True)
            
            with tabs[2]:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Original & Processed Audio")
                    st.markdown(generate_audio_player(fs, results['clean'], "Original Audio"), unsafe_allow_html=True)
                    st.markdown(generate_audio_player(fs, results['noisy'], "Noisy Modulated Audio"), unsafe_allow_html=True)
                    st.markdown(generate_audio_player(fs, results['demod'], "Demodulated Audio"), unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### Filtered Audio")
                    st.markdown(generate_audio_player(fs, results['yL'], "LMS Filtered"), unsafe_allow_html=True)
                    st.markdown(generate_audio_player(fs, results['yN'], "NLMS Filtered"), unsafe_allow_html=True)
                    st.markdown(generate_audio_player(fs, results['yR'], "RLS Filtered"), unsafe_allow_html=True)
                
                st.markdown("### Download Audio Files")
                col_d1, col_d2, col_d3 = st.columns(3)
                
                with col_d1:
                    st.markdown(create_download_link([fs, results['clean']], "original.wav", "Download Original Audio"), unsafe_allow_html=True)
                    st.markdown(create_download_link([fs, results['noisy']], "noisy.wav", "Download Noisy Audio"), unsafe_allow_html=True)
                
                with col_d2:
                    st.markdown(create_download_link([fs, results['yL']], f"LMS_{mod_type}_{noise_type}.wav", "Download LMS Filtered"), unsafe_allow_html=True)
                    st.markdown(create_download_link([fs, results['yN']], f"NLMS_{mod_type}_{noise_type}.wav", "Download NLMS Filtered"), unsafe_allow_html=True)
                
                with col_d3:
                    st.markdown(create_download_link([fs, results['yR']], f"RLS_{mod_type}_{noise_type}.wav", "Download RLS Filtered"), unsafe_allow_html=True)
                    st.markdown(create_download_link([fs, results['demod']], "demodulated.wav", "Download Demodulated"), unsafe_allow_html=True)
    
    else:
        if input_option == "Upload File" and uploaded_file is not None:
            audio_preview = st.audio(uploaded_file, format='audio/wav')
        elif input_option == "Record Audio" and audio_bytes:
            audio_preview = st.audio(audio_bytes, format='audio/wav')
            
        if audio_data is not None:
            waveform_fig = plt.figure(figsize=(10, 2))
            plt.plot(audio_data)
            plt.title("Audio Waveform")
            plt.xlabel("Sample")
            plt.ylabel("Amplitude")
            st.pyplot(waveform_fig)
        
        st.info("👆 Adjust the parameters in the sidebar and click 'Process Audio' to start the modulation and filtering process.")
else:
    st.info("👈 Please upload or record an audio file to begin. Then configure the modulation and filtering parameters in the sidebar.")
    
    st.markdown("""
    ### About This App
    
    This application simulates and analyzes the process of modulating audio signals, adding noise, and then applying different adaptive filtering techniques to recover the original signal.
    
    #### Features:
    - **Modulation Options**: AM, DSBSC, and VSB
    - **Noise Types**: White (AWGN) and Colored noise
    - **Adaptive Filters**: LMS, NLMS, and RLS algorithms
    - **Visualizations**: Time domain, frequency domain, and SNR performance metrics
    
    #### How to Use:
    1. Upload a WAV audio file
    2. Adjust parameters in the sidebar
    3. Click "Process Audio"
    4. Explore the visualizations and download filtered results
    
    #### Parameter Guidelines:
    - **Filter Order (M)**: Higher values may improve filtering but increase computation
    - **Step Size (μ)**: Controls adaptation speed (0.01 is typically a good value)
    - **NLMS Parameter (a)**: Prevents division by zero (1e-3 is usually appropriate)
    - **RLS Forgetting Factor (λ)**: Values close to 1 maintain longer memory
    """)