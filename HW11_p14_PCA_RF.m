%% =========================================================================
%  11주차 과제 - 강의자료 14페이지 실습
%  [기존]     4개 특징(X1~X4) -> 정규화 -> Random Forest 학습 -> 평가
%  [PCA 활용] 4개 특징 -> 정규화 -> PCA(회전행렬) -> PC 일부로 학습
%             -> 평가 데이터에도 같은 회전행렬 적용 -> 같은 개수의 PC로 평가
%  데이터: fisheriris (150개, 3품종)
%  학번: 202210857
% =========================================================================
clear; close all; clc;

load fisheriris

%% 1. 품종 이름(문자) -> 숫자 라벨 (setosa=1, versicolor=2, virginica=3)
spcs2num = zeros(length(species), 1);
for k = 1:1:length(species)
    if strcmp(species(k), 'setosa') == 1
        spcs2num(k, 1) = 1;
    elseif strcmp(species(k), 'versicolor') == 1
        spcs2num(k, 1) = 2;
    elseif strcmp(species(k), 'virginica') == 1
        spcs2num(k, 1) = 3;
    end
end

%% 2. 학습/평가 데이터 나누기 (품종마다 85% 학습, 15% 평가)
rng(3)   % 매번 같은 결과가 나오도록 난수 고정
[tr_idx1, ~, ts_idx1] = dividerand(1:1:50,    0.85, 0, 0.15);
[tr_idx2, ~, ts_idx2] = dividerand(51:1:100,  0.85, 0, 0.15);
[tr_idx3, ~, ts_idx3] = dividerand(101:1:150, 0.85, 0, 0.15);

tr_id = [tr_idx1 tr_idx2 tr_idx3];
ts_id = [ts_idx1 ts_idx2 ts_idx3];

tr_data  = meas(tr_id, :);       % 학습 데이터 (특징 X1~X4)
tr_label = spcs2num(tr_id, :);
ts_data  = meas(ts_id, :);       % 평가 데이터
ts_label = spcs2num(ts_id, :);

%% 3. 데이터 정규화 (z-score)
% 평균, 표준편차는 "학습 데이터"에서만 구하고, 평가 데이터에도 같은 값을 사용
tr_mean = mean(tr_data);
tr_std  = std(tr_data);

notr_data = zeros(size(tr_data));
for kk = 1:1:4
    notr_data(:, kk) = (tr_data(:, kk) - tr_mean(1, kk)) / tr_std(1, kk);
end

nots_data = zeros(size(ts_data));
for kk = 1:1:4
    nots_data(:, kk) = (ts_data(:, kk) - tr_mean(1, kk)) / tr_std(1, kk);
end

%% ========================= [기존] 4개 특징 =========================
%% 4. 4개 특징으로 Random Forest 학습 (나무 50개)
rng(1)   % 모델마다 같은 조건으로 학습되도록 고정
Mdl_f4 = TreeBagger(50, notr_data, tr_label, Method="classification");

%% 5. 평가 데이터로 성능 평가
est_label_f4 = predict(Mdl_f4, nots_data);   % 결과가 문자 셀('1','2','3')로 나옴
est_label_f4 = cell2mat(est_label_f4);
est_label_f4 = str2num(est_label_f4);        % 숫자로 변환

acc_f4 = sum(est_label_f4 == ts_label) / length(ts_label) * 100;

figure;
cm = confusionchart(ts_label, est_label_f4);
cm.Title = sprintf('[기존] X1~X4 사용, 정확도 %.1f%%', acc_f4);

%% ========================= [PCA 활용] =========================
%% 6. 학습 데이터에 PCA 적용 -> 회전행렬(coeff) 도출
% coeff     : 회전행렬 (4x4, 각 열이 PC1~PC4 방향)
% tr_score  : 회전된 학습 데이터 (PC1~PC4 값)
% explained : 각 PC가 설명하는 분산 비율(%)
% mu        : PCA가 사용한 평균 (정규화했으므로 거의 0)
[coeff, tr_score, latent, tsquared, explained, mu] = pca(notr_data);

fprintf('===== 회전행렬 coeff (열 = PC1~PC4) =====\n');
disp(coeff);
fprintf('===== 각 PC의 설명 비율(%%) / 누적(%%) =====\n');
disp([explained cumsum(explained)]);

figure;
bar(explained); hold on;
plot(cumsum(explained), 'ro-', 'LineWidth', 1.5); hold off;
xlabel('주성분'); ylabel('설명 비율 (%)');
xticklabels({'PC1', 'PC2', 'PC3', 'PC4'});
legend('PC별', '누적', 'Location', 'east');
title('주성분별 설명 비율');

%% 7. 평가 데이터에 "학습 데이터의" 회전행렬 적용
% 평가 데이터로 PCA를 새로 하면 안 됨! 학습 때 만든 mu, coeff를 그대로 사용
ts_score = (nots_data - mu) * coeff;   % mu가 거의 0이라 nots_data*coeff와 거의 같음

%% 8. 특징 공간 vs PC 공간 산점도 (학습 데이터)
idx1 = find(tr_label == 1);
idx2 = find(tr_label == 2);
idx3 = find(tr_label == 3);

figure;
subplot(221);
plot(notr_data(idx1, 1), notr_data(idx1, 2), 'ro'); hold on;
plot(notr_data(idx2, 1), notr_data(idx2, 2), 'go');
plot(notr_data(idx3, 1), notr_data(idx3, 2), 'bo'); hold off;
title('학습: 특징1 vs. 특징2');
subplot(222);
plot(notr_data(idx1, 3), notr_data(idx1, 4), 'ro'); hold on;
plot(notr_data(idx2, 3), notr_data(idx2, 4), 'go');
plot(notr_data(idx3, 3), notr_data(idx3, 4), 'bo'); hold off;
title('학습: 특징3 vs. 특징4');
subplot(223);
plot(tr_score(idx1, 1), tr_score(idx1, 2), 'ro'); hold on;
plot(tr_score(idx2, 1), tr_score(idx2, 2), 'go');
plot(tr_score(idx3, 1), tr_score(idx3, 2), 'bo'); hold off;
title('학습: PC1 vs. PC2');
subplot(224);
plot(tr_score(idx1, 3), tr_score(idx1, 4), 'ro'); hold on;
plot(tr_score(idx2, 3), tr_score(idx2, 4), 'go');
plot(tr_score(idx3, 3), tr_score(idx3, 4), 'bo'); hold off;
title('학습: PC3 vs. PC4');

%% 9. 평가 데이터도 같은 그림으로 확인
idx1 = find(ts_label == 1);
idx2 = find(ts_label == 2);
idx3 = find(ts_label == 3);

figure;
subplot(221);
plot(nots_data(idx1, 1), nots_data(idx1, 2), 'ro'); hold on;
plot(nots_data(idx2, 1), nots_data(idx2, 2), 'go');
plot(nots_data(idx3, 1), nots_data(idx3, 2), 'bo'); hold off;
title('평가: 특징1 vs. 특징2');
subplot(222);
plot(nots_data(idx1, 3), nots_data(idx1, 4), 'ro'); hold on;
plot(nots_data(idx2, 3), nots_data(idx2, 4), 'go');
plot(nots_data(idx3, 3), nots_data(idx3, 4), 'bo'); hold off;
title('평가: 특징3 vs. 특징4');
subplot(223);
plot(ts_score(idx1, 1), ts_score(idx1, 2), 'ro'); hold on;
plot(ts_score(idx2, 1), ts_score(idx2, 2), 'go');
plot(ts_score(idx3, 1), ts_score(idx3, 2), 'bo'); hold off;
title('평가: PC1 vs. PC2');
subplot(224);
plot(ts_score(idx1, 3), ts_score(idx1, 4), 'ro'); hold on;
plot(ts_score(idx2, 3), ts_score(idx2, 4), 'go');
plot(ts_score(idx3, 3), ts_score(idx3, 4), 'bo'); hold off;
title('평가: PC3 vs. PC4');

%% 10. 원하는 개수(n_pc)의 PC로 학습 -> 같은 개수로 평가
% n_pc = 1이면 PC1만, 2이면 PC1~PC2, ... 4이면 PC1~PC4 사용
acc_pc    = zeros(1, 4);
est_pc    = cell(1, 4);
for n_pc = 1:4
    rng(1)   % [기존] 모델과 같은 조건
    Mdl = TreeBagger(50, tr_score(:, 1:n_pc), tr_label, Method="classification");

    est_label = predict(Mdl, ts_score(:, 1:n_pc));   % 학습과 같은 개수의 PC 대입
    est_label = cell2mat(est_label);
    est_label = str2num(est_label);

    est_pc{n_pc} = est_label;
    acc_pc(n_pc) = sum(est_label == ts_label) / length(ts_label) * 100;
end

%% 11. 예: PC1~PC2 (2개) 사용 결과
figure;
cm = confusionchart(ts_label, est_pc{2});
cm.Title = sprintf('[PCA 활용] PC1~PC2 사용, 정확도 %.1f%%', acc_pc(2));

figure;
subplot(211); bar(est_pc{2});  axis tight; title('예측 라벨 (PC1~PC2)');
subplot(212); bar(ts_label);   axis tight; title('실제 라벨');

%% 12. 결과 비교
fprintf('\n===== 평가 데이터 정확도 비교 =====\n');
fprintf('[기존]     X1~X4 (4개)  : %.1f %%\n', acc_f4);
for n_pc = 1:4
    fprintf('[PCA 활용] PC1~PC%d (%d개) : %.1f %%   (누적 설명 비율 %.1f %%)\n', ...
            n_pc, n_pc, acc_pc(n_pc), sum(explained(1:n_pc)));
end

figure;
bar([acc_f4 acc_pc]);
xticklabels({'기존 X1~X4', 'PC1', 'PC1~2', 'PC1~3', 'PC1~4'});
ylabel('정확도 (%)'); ylim([0 105]); grid on;
title('기존 vs PCA 활용 (사용한 PC 개수별) 정확도');
