clc; clear; close all

%% 10 W Microchannel

Temperature_10W_MC_fan_100 = readmatrix("MaxT_10W_MC_F100");

figure

plot(Temperature_10W_MC_fan_100(:,3),Temperature_10W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

%% 20 W Microchannel

Temperature_20W_MC_fan_100 = readmatrix("MaxT_20W_MC_F100");

figure
plot(Temperature_20W_MC_fan_100(:,3),Temperature_20W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 30 W MC

Temperature_30W_MC_fan_100 = readmatrix("MaxT_30W_MC_F100");

figure

plot(Temperature_30W_MC_fan_100(:,3),Temperature_30W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

%% 40 W MC
Temperature_40W_MC_fan_100 = readmatrix("MaxT_40W_MC_F100");

figure

plot(Temperature_40W_MC_fan_100(:,3),Temperature_40W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 50 W MC
Temperature_50W_MC_fan_100 = readmatrix("MaxT_50W_MC_F100");

figure
plot(Temperature_50W_MC_fan_100(:,3),Temperature_50W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 60 W MC
Temperature_60W_MC_fan_100 = readmatrix("MaxT_60W_MC_F100");

figure
plot(Temperature_60W_MC_fan_100(:,3),Temperature_60W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 70 W MC
Temperature_70W_MC_fan_100 = readmatrix("MaxT_70W_MC_F100");

figure

plot(Temperature_70W_MC_fan_100(:,3),Temperature_70W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 80 W MC
Temperature_80W_MC_fan_100 = readmatrix("MaxT_80W_MC_F100");

figure
plot(Temperature_80W_MC_fan_100(:,3),Temperature_80W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 90 W MC
Temperature_90W_MC_fan_100 = readmatrix("MaxT_90W_MC_F100");

figure
plot(Temperature_90W_MC_fan_100(:,3),Temperature_90W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

%% 100 W MC
Temperature_100W_MC_fan_100 = readmatrix("MaxT_100W_MC_F100");

figure
plot(Temperature_100W_MC_fan_100(:,3),Temperature_100W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

%% 110 W MC
Temperature_110W_MC_fan_100 = readmatrix("MaxT_110W_MC_F100");

figure
plot(Temperature_110W_MC_fan_100(:,3),Temperature_110W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')


%% 120 W MC
Temperature_120W_MC_fan_100 = readmatrix("MaxT_120W_MC_F100");

figure
plot(Temperature_120W_MC_fan_100(:,3),Temperature_120W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

%% 123 W MC with cooling curve. Cannot provide more than 123 W due to current limitations (0-8 A) in power supply
Temperature_123W_MC_fan_100 = readmatrix("MaxT_123W_MC_F100");

figure
plot(Temperature_123W_MC_fan_100(:,3),Temperature_123W_MC_fan_100(:,4),'ks-','MarkerSize',5,'MarkerEdgeColor','black',...
    'MarkerFaceColor','black','linewidth',1.5);
hold on
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^\circC)');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

Power1 = [10 20 30 35];
Power2 = [10 20 30 40 50 60 70 80 83.5];
%y = [Power(1:8),Power(end-2:end)];
y = [10 20 30 40 50 60 70 80 90 100 110];
z = [2.976*3.7 3.531*5.7 4.030*7.5 4.529*9 4.972*10.1 5.415*11.3 5.803*12.1 6.191*13.0 6.524*13.9 6.856*14.6 7.189*15.5 7.466*16.1 123];


Temperature_No_fan = [48.8527 86.1963 106.325 119.5470];
Temperature_fan_50 = [45.4684 62.9199 73.4477 82.3004 93.6788 103.727 111.01 120.716 124.159];
Temperature_fan_100 = [43.1912 59.8945 67.5367 76.5355 92.1874 94.0457 102.43 107.669 111.3 116.671 120.081];
Temperature_fan_100_MC = [41.9386 52.5233 62.0244 70.8367 77.8338 85.2231 89.2382 95.2997 101.458 109.082 114.822 119.672 120.306];


Temperature_No_fan_data_fit = linspace(10,30,30);
Temperature_No_fan_data_poly2_fit = -0.0494*(Power1).^2 + 4.964 *Power1 + 4.7287;

Temperature_fan_50_data_fit = linspace(10,60,30);
Temperature_fan_50_data_poly2_fit = -0.0039*(Power2).^2 + 1.3933 *Power2 +33.986;


Temperature_fan_100_data_fit = linspace(10,110,30);
Temperature_fan_100_data_poly2_fit = -0.0054*(y).^2 + 1.3952 *y +31.497;


Temperature_fan_100_MC_data_poly2_fit = -0.002*(z).^2 + 0.9481*z +33.919;


figure
plot(Power1,Temperature_No_fan,'ko','MarkerSize',5,'MarkerEdgeColor','black','MarkerFaceColor','black','linewidth',1.5);
hold on;
plot(Power2,Temperature_fan_50,'bs','MarkerSize',5,'MarkerEdgeColor','blue','MarkerFaceColor','blue','linewidth',1.5);
hold on;
plot(y,Temperature_fan_100,'r^','MarkerSize',5,'MarkerEdgeColor','red','MarkerFaceColor','red','linewidth',1.5);
hold on;
plot(z,Temperature_fan_100_MC,'g<','MarkerSize',5,'MarkerEdgeColor','green','MarkerFaceColor','green','linewidth',1.5);
hold on;
plot(Power2, Temperature_fan_50_data_poly2_fit,'b--')
hold on;
plot(y, Temperature_fan_100_data_poly2_fit,'r--')
hold on;
plot(Power1, Temperature_No_fan_data_poly2_fit,'k--')
hold on;
plot(z,Temperature_fan_100_MC_data_poly2_fit,'g--')


xlabel('Power, (W)')
ylabel('Temperature, \itT\rm (^\circC)');

legend('No Fan', '50% Fan','100% Fan','100% Fan MC');
set(gca,'FontSize',16);
set(gca,'FontName','Arial')
