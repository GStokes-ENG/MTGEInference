

    Y = [UBC_20z(:), UBC_30z(:)];

    figure;
    b = bar(1:size(Y, 1), Y, 'grouped');
    ax = gca;
    ax.YScale = 'log';
    set(b, 'BaseValue', 1e-4);
    ax.YLim = [1e-4, 1e5];
    ax.XTick = 1:size(Y, 1);

    xlabel('Eigenvalue index');
    ylabel('Eigenvalue');
    title('Eigenvalues by path');
    legend(b, {'20mm depth', '300mm depth'}, 'Location', 'best');
    grid on;
