%% =========================================================================
%  11주차 과제 - 강의자료 12페이지
%  PCA를 직접 계산하기: 평균 -> 분산/공분산 -> 공분산 행렬 -> 고유값 분해(회전행렬)
%  데이터: fisheriris setosa 10개의 꽃잎 길이(X1), 꽃잎 너비(X2)  (엑셀 실습자료와 동일)
%  학번: 202210857
% =========================================================================
clear; close all; clc;

load fisheriris

%% 1. 데이터 준비
% meas의 3번째 열 = 꽃잎 길이(X1), 4번째 열 = 꽃잎 너비(X2)
% 1~10번 행 = setosa 10개 (엑셀 D6:D15, H6:H15와 같은 값)
X  = meas(1:10, 3:4);     % 10 x 2 행렬
x1 = X(:, 1);
x2 = X(:, 2);
N  = size(X, 1);          % 데이터 개수 = 10

%% 2. 평균 (엑셀 D16, H16)
m1 = sum(x1) / N;
m2 = sum(x2) / N;

%% 3. 편차 = 각 값 - 평균 (엑셀 E열, I열)
d1 = x1 - m1;
d2 = x2 - m2;

%% 4. 분산 = 편차 제곱의 평균 (엑셀 F17, J17)
%    엑셀처럼 N(=10)으로 나눔
var1 = sum(d1.^2) / N;
var2 = sum(d2.^2) / N;

%% 5. 공분산 = (X1 편차 x X2 편차)의 평균 (엑셀 L16)
cov12 = sum(d1 .* d2) / N;

fprintf('===== 엑셀과 같은 계산 결과 =====\n');
fprintf('X1 평균 = %.4f,  X2 평균 = %.4f\n', m1, m2);
fprintf('X1 분산 = %.4f,  X2 분산 = %.4f\n', var1, var2);
fprintf('X1, X2 공분산 = %.4f\n\n', cov12);

%% 6. 공분산 행렬 만들기
%    대각선 = 각 특징의 분산, 나머지 = 공분산
C = [var1   cov12;
     cov12  var2 ];

% 내장함수로 확인: cov(X, 1)은 N으로 나누는 공분산 (cov(X)는 N-1로 나눔)
C_check = cov(X, 1);
fprintf('직접 만든 공분산 행렬 C\n');  disp(C);
fprintf('내장함수 cov(X,1) 결과\n');     disp(C_check);

%% 7. 고유값 분해 -> 고유벡터 = 회전행렬
%    C * V = V * D  (V: 고유벡터(열 방향), D: 고유값(대각행렬))
[V, D] = eig(C);

% eig는 고유값을 작은 순서로 주므로, 큰 순서(PC1, PC2 순)로 정렬
[lambda, order] = sort(diag(D), 'descend');
V = V(:, order);

% 고유벡터는 부호(+/-)가 바뀌어도 같은 방향 축이므로
% pca 함수와 같은 규칙(각 열에서 절댓값이 가장 큰 원소를 +로)으로 부호를 맞춤
for k = 1:2
    [~, imax] = max(abs(V(:, k)));
    if V(imax, k) < 0
        V(:, k) = -V(:, k);
    end
end

% 각 주성분이 설명하는 분산 비율(%)
explained_manual = lambda / sum(lambda) * 100;

fprintf('고유값(PC1, PC2) = %.5f, %.5f\n', lambda(1), lambda(2));
fprintf('설명 비율(%%)     = %.2f, %.2f\n', explained_manual(1), explained_manual(2));
fprintf('회전행렬 V (1열 = PC1 방향, 2열 = PC2 방향)\n');  disp(V);

%% 8. 회전행렬 적용 -> 주성분 점수(PC score)
%    평균을 뺀 데이터(중심화)에 회전행렬을 곱함
Xc = [d1 d2];             % = X - [m1 m2]
score_manual = Xc * V;

%% 9. 내장함수 pca와 비교
[coeff, score, latent, ~, explained, mu] = pca(X);

fprintf('===== pca 함수와 비교 =====\n');
fprintf('회전행렬 차이 (0에 가까우면 같음)   : %.2e\n', max(abs(coeff(:) - V(:))));
fprintf('PC score 차이 (0에 가까우면 같음)   : %.2e\n', max(abs(score(:) - score_manual(:))));
fprintf('설명 비율 차이 (0에 가까우면 같음)  : %.2e\n', max(abs(explained - explained_manual)));
% 참고: pca의 latent는 N-1로 나눈 분산이라 lambda*N/(N-1)과 같음
fprintf('latent = %.5f, %.5f  /  lambda*N/(N-1) = %.5f, %.5f\n', ...
        latent(1), latent(2), lambda(1)*N/(N-1), lambda(2)*N/(N-1));

%% 10. 그림: 원래 데이터 위의 PC 축, 회전 후 데이터
figure;
subplot(121);
plot(x1, x2, 'bo'); hold on;
plot(m1, m2, 'k+', 'MarkerSize', 12, 'LineWidth', 2);     % 평균점
s1 = 3 * sqrt(lambda(1));                                 % 축 길이(보기 좋게)
s2 = 3 * sqrt(lambda(2));
plot([m1 - s1*V(1,1), m1 + s1*V(1,1)], [m2 - s1*V(2,1), m2 + s1*V(2,1)], 'r-', 'LineWidth', 2);
plot([m1 - s2*V(1,2), m1 + s2*V(1,2)], [m2 - s2*V(2,2), m2 + s2*V(2,2)], 'g-', 'LineWidth', 2);
hold off; axis equal; grid on;
xlabel('X1 (꽃잎 길이)'); ylabel('X2 (꽃잎 너비)');
legend('데이터', '평균', 'PC1 방향', 'PC2 방향', 'Location', 'best');
title('원래 데이터와 주성분 축');

subplot(122);
plot(score_manual(:,1), score_manual(:,2), 'bo'); grid on; axis equal;
xlabel('PC1'); ylabel('PC2');
title('회전행렬 적용 후 (PC score)');
