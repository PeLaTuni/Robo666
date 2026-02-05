%%
% Manual point extraction
clearvars
close all
clc

% a)
% Setup
files = dir(fullfile('C:\Users\txpela\OneDrive - TUNI.fi\Tiedostot\MATLAB\data', '**', '*.csv'));
num_points = length(files);
clicked_points = zeros(num_points, 2);
figure('Name','Interactive Labeling','NumberTitle','off');

% Loop
buttons = zeros(num_points, 1);
for k = 1:num_points
    clf;

    % Get data
    file = files(k);
    
    % Only rectangles
    if file.name(1) == "S"
        continue
    end

    % Read data
    t = readtable(fullfile(file.folder, file.name));
    M = table2array(t);
    M = M(:,2:3);

    % Smoothing
    polynomial_order = 3;
    frame_length = 5;
    smooth_Slip = sgolayfilt(M(:,2), polynomial_order, frame_length);

    % Plot the current datapoint
    plot(M(:,1), M(:,2), 'b-', 'LineWidth', 2);
    hold on;
    grid on;
    xlabel('Pressure'); ylabel('Slippage');

    title(sprintf('Datapoint %d/%d: Click on the screen to record a point', k, num_points));

    % Let user click on figure
    [x, y, button] = ginput(1);  % Waits for one mouse click
    buttons(k) = button;

    % Store clicked point
    clicked_points(k,:) = [x, y];

    % Secodary point
    % idx = find(M(:,2) > 6.0, 1, 'first');
    % if isempty(idx)
    %     idx = length(M);
    % end
    % clicked_points(k,:) = M(idx,:);
end
close;

% Save the results
% rect_primary_points = clicked_points;
% save('rect_primary_points.mat', 'rect_primary_points');
% disp('All points recorded and saved to rect_primary_points.mat');



%%
% Visualization
clearvars
close all
clc

% a)
load rect_primary_points.mat
load rect_secondary_points.mat
files = dir(fullfile('C:\Users\txpela\OneDrive - TUNI.fi\Tiedostot\MATLAB\data', '**', '*.csv'));
pri = rect_primary_points;
sec = rect_secondary_points;
hold on
for i = 1:length(pri)
    file = files(i);

    % Only rectangles
    if file.name(1) == "S"
        continue
    end

    % Config-stuff
    name_stripped = file.name(1:end-4);
    config = split(name_stripped, "_");
    shape = config{1};
    width = sscanf(config{2}, "%dmm");
    velocity = sscanf(config{3}, "%dmms");
    acceleration = sscanf(config{4}, "%dacc");
    weight = sscanf(config{5}, "%dg");
    config = [width, velocity, acceleration, weight];

    % Color
    c = weight;
    max_c = 492;
    min_c = 214;
    colormap(jet);  % you can use 'parula', 'hot', etc.
    colors = colormap;
    nColors = size(colors,1);
    cIdx = round((c - min_c) / (max_c-min_c) * (nColors-1))+1;
    
    %plot([pri(i,1), sec(i,1)], [pri(i,2), sec(i,2)], "--")
    plot([pri(i,1), sec(i,1)], [width/40 - 0.1*sqrt(acceleration/100), width/40 - 0.1*sqrt(acceleration/100)], "--", 'Color', colors(cIdx,:))
    plot(pri(i,1), width/40 - 0.1*sqrt(acceleration/100), "o", 'Color', colors(cIdx,:), "MarkerSize", 50*sqrt(sqrt(acceleration/100)))
    plot(sec(i,1), width/40 - 0.1*sqrt(acceleration/100), "x", 'Color', colors(cIdx,:), "MarkerSize", 50*sqrt(sqrt(acceleration/100)))
    colorbar
    xlim([2,14])
    ylim([-0.1,1.1])
    pause(0.1)
end