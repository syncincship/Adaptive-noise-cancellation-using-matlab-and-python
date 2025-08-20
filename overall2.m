clear; clc; close all;

M      = 8;       
mu     = 0.01;    
a      = 1e-3;    
lambda = 0.99;    
fc     = 10000;   
modTypes = {'AM', 'DSBSC', 'VSB'};
noiseTypes = {'awgn', 'colored'};

[clean, Fs] = audioread('hello-46355.wav');
if size(clean,2) > 1
    clean = mean(clean, 2);
end
clean = clean / max(abs(clean));
t = (0:length(clean)-1)' / Fs;

results = [];

for m = 1:length(modTypes)
    for n = 1:length(noiseTypes)

        carrier = cos(2*pi*fc*t);
        switch modTypes{m}
            case 'AM'
                modulated = (1 + clean) .* carrier;
            case 'DSBSC'
                modulated = clean .* carrier;
            case 'VSB'
                modulated = (1 + 0.5 * clean) .* carrier;
        end

        switch noiseTypes{n}
            case 'awgn'
                noisy = modulated + 0.05 * randn(size(modulated));
            case 'colored'
                w = randn(size(modulated));
                b = [1 0.5]; a_filt = 1;
                colored = filter(b, a_filt, w);
                noisy = modulated + 0.05 * colored;
        end

        switch modTypes{m}
            case 'AM'
                demod = abs(hilbert(noisy)) - 1;
            case {'DSBSC', 'VSB'}
                demod = 2 * noisy .* carrier;
        end

        demod = demod(:);
        demod = demod - mean(demod);
        demod = demod / max(abs(demod));

        x_full = [zeros(M,1); demod];

        [~, yL, ~] = myLMS(clean, x_full, mu, M);
        [~, yN, ~] = myNLMS(clean, x_full, mu, M, a);
        [~, yR, ~] = myRLS(clean, x_full, lambda, M);

        baseName = sprintf('%s_%s', modTypes{m}, noiseTypes{n});
        audiowrite(['denoised_LMS_' baseName '.wav'],  yL, Fs);
        audiowrite(['denoised_NLMS_' baseName '.wav'], yN, Fs);
        audiowrite(['denoised_RLS_' baseName '.wav'],  yR, Fs);

        snrL = 10 * log10(sum(clean.^2) / sum((clean - yL).^2));
        snrN = 10 * log10(sum(clean.^2) / sum((clean - yN).^2));
        snrR = 10 * log10(sum(clean.^2) / sum((clean - yR).^2));

        mseL = mean((clean - yL).^2);
        mseN = mean((clean - yN).^2);
        mseR = mean((clean - yR).^2);

        frame_step = 1000;
        max_len = min([length(clean), length(yL), length(yN), length(yR)]);
        frame_indices = frame_step:frame_step:max_len;

        snr_cum = zeros(length(frame_indices), 3);
        mse_cum = zeros(length(frame_indices), 3);
        outputs = {yL, yN, yR};
        method_names = {'LMS', 'NLMS', 'RLS'};

        for k = 1:length(outputs)
            for i = 1:length(frame_indices)
                idx = frame_indices(i);
                snr_cum(i, k) = 10 * log10(sum(clean(1:idx).^2) / ...
                                  (sum((clean(1:idx) - outputs{k}(1:idx)).^2) + eps));
                mse_cum(i, k) = mean((clean(1:idx) - outputs{k}(1:idx)).^2);
            end
        end

        figure('Name', sprintf('Cumulative SNR vs Frame: %s + %s', modTypes{m}, noiseTypes{n}));
        plot(frame_indices, snr_cum(:,1), 'r', 'LineWidth', 1.2); hold on;
        plot(frame_indices, snr_cum(:,2), 'g', 'LineWidth', 1.2);
        plot(frame_indices, snr_cum(:,3), 'b', 'LineWidth', 1.2);
        xlabel('Sample Index');
        ylabel('Cumulative SNR (dB)');
        legend(method_names, 'Location', 'southeast');
        title(sprintf('Cumulative SNR: %s + %s', modTypes{m}, noiseTypes{n}));
        grid on;

        figure('Name', sprintf('Cumulative MSE vs Frame: %s + %s', modTypes{m}, noiseTypes{n}));
        semilogy(frame_indices, mse_cum(:,1), 'r', 'LineWidth', 1.2); hold on;
        semilogy(frame_indices, mse_cum(:,2), 'g', 'LineWidth', 1.2);
        semilogy(frame_indices, mse_cum(:,3), 'b', 'LineWidth', 1.2);
        xlabel('Sample Index');
        ylabel('Cumulative MSE (log scale)');
        legend(method_names, 'Location', 'northeast');
        title(sprintf('Cumulative MSE: %s + %s', modTypes{m}, noiseTypes{n}));
        grid on;

        results = [results; {modTypes{m}, noiseTypes{n}, snrL, snrN, snrR, mseL, mseN, mseR}];
    end
end

results_table = cell2table(results, 'VariableNames', ...
    {'Modulation', 'NoiseType', 'SNR_LMS', 'SNR_NLMS', 'SNR_RLS', 'MSE_LMS', 'MSE_NLMS', 'MSE_RLS'});
disp(results_table);

figure('Name', 'SNR Comparison');
bar(categorical(string(results_table.Modulation) + " + " + string(results_table.NoiseType)), ...
    [results_table.SNR_LMS, results_table.SNR_NLMS, results_table.SNR_RLS]);
legend('LMS', 'NLMS', 'RLS');
ylabel('SNR (dB)');
title('SNR Comparison across Modulation, Noise, and Filters');
grid on;

figure('Name', 'MSE Comparison');
bar(categorical(string(results_table.Modulation) + " + " + string(results_table.NoiseType)), ...
    [results_table.MSE_LMS, results_table.MSE_NLMS, results_table.MSE_RLS]);
legend('LMS', 'NLMS', 'RLS');
ylabel('MSE');
title('MSE Comparison across Modulation, Noise, and Filters');
grid on;

function [e, y, w] = myLMS(d, x, mu, M)
    N = length(d);
    w = zeros(M, N); y = zeros(N,1); e = zeros(N,1); w1 = zeros(M,1);
    for n = 1:N
        xn = x(n+(0:M-1));
        y(n) = w1' * xn;
        e(n) = d(n) - y(n);
        w1 = w1 + mu * e(n) * xn;
        w(:,n) = w1;
    end
end

function [e, y, w] = myNLMS(d, x, mu, M, a)
    N = length(d);
    w = zeros(M, N); y = zeros(N,1); e = zeros(N,1); w1 = zeros(M,1);
    for n = 1:N
        xn = x(n+(0:M-1));
        y(n) = w1' * xn;
        k = mu / (a + xn' * xn);
        e(n) = d(n) - y(n);
        w1 = w1 + k * e(n) * xn;
        w(:,n) = w1;
    end
end

function [e, y, w] = myRLS(d, x, lambda, M)
    N = length(d);
    delta = 1e-2;
    P = eye(M)/delta;
    w1 = zeros(M,1);
    y = zeros(N,1); e = zeros(N,1); w = zeros(M, N);
    for n = 1:N
        xn = x(n+(0:M-1));
        K = (P * xn) / (lambda + xn' * P * xn);
        y(n) = w1' * xn;
        e(n) = d(n) - y(n);
        w1 = w1 + K * e(n);
        P = (P - K * xn' * P) / lambda;
        w(:,n) = w1;
    end
end
