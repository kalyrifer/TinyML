clc; clear; close all

%% 10 W 
Temperature_10W_No_fan = readmatrix("Max_T_10W_No_Fan"); 
Temperature_10W_fan_50 = readmatrix("Max_T_10W_Fan_50");
Temperature_10W_fan_100 = readmatrix("Max_T_10W_Fan_100");

%% 20 W 
Temperature_20W_No_fan = readmatrix("Max_T_20W_No_Fan"); 
Temperature_20W_fan_50 = readmatrix("Max_T_20W_Fan_50");
Temperature_20W_fan_100 = readmatrix("Max_T_20W_Fan_100");

%% 30 W 
Temperature_30W_No_fan = readmatrix("Max_T_30W_No_Fan"); 
Temperature_30W_fan_50 = readmatrix("Max_T_30W_Fan_50");
Temperature_30W_fan_100 = readmatrix("Max_T_30W_Fan_100");

%% 35 W 
Temperature_35W_No_fan = readmatrix("Max_T_35W_No_Fan"); 

%% 40 W 
Temperature_40W_fan_50 = readmatrix("Max_T_40W_Fan_50");
Temperature_40W_fan_100 = readmatrix("Max_T_40W_Fan_100");

%% 50 W 
Temperature_50W_fan_50 = readmatrix("Max_T_50W_Fan_50");
Temperature_50W_fan_100 = readmatrix("Max_T_50W_Fan_100");

%% 60 W 
Temperature_60W_fan_50 = readmatrix("Max_T_60W_Fan_50");
Temperature_60W_fan_100 = readmatrix("Max_T_60W_Fan_100");

%% 70 W 
Temperature_70W_fan_50 = readmatrix("Max_T_70W_Fan_50");
Temperature_70W_fan_100 = readmatrix("Max_T_70W_Fan_100");

%% 83.5 W 
Temperature_83_5_W_fan_50 = readmatrix("Max_T_83_5_W_Fan_50");

%% 90 W 
Temperature_90W_fan_100 = readmatrix("Max_T_90W_Fan_100");

%% 100 W 
Temperature_100W_fan_100 = readmatrix("Max_T_100W_Fan_100");

%% 110 W 
Temperature_110W_fan_100 = readmatrix("Max_T_110W_Fan_100");

%% Plot base plate temperature
Power1 = [10 20 30 35];
Power2 = [10 20 30 40 50 60 70 80 83.5];
y = [10 20 30 40 50 60 70 80 90 100 110];
Temperature_No_fan = [48.8527 86.1963 106.325 119.5470];
Temperature_fan_50 = [45.4684 62.9199 73.4477 82.3004 93.6788 103.727 111.01 120.716 124.159];
Temperature_fan_100 = [43.1912 59.8945 67.5367 76.5355 92.1874 94.0457 102.43 107.669 111.3 116.671 120.081];

Temperature_No_fan_data_fit = linspace(10,30,30);
Temperature_No_fan_data_poly2_fit = -0.0494*(Power1).^2 + 4.964 *Power1 + 4.7287;

Temperature_fan_50_data_fit = linspace(10,60,30);
Temperature_fan_50_data_poly2_fit = -0.0039*(Power2).^2 + 1.3933 *Power2 +33.986;

Temperature_fan_100_data_fit = linspace(10,110,30);
Temperature_fan_100_data_poly2_fit = -0.0054*(y).^2 + 1.3952 *y +31.497;

figure
plot(Power1,Temperature_No_fan,'ko','MarkerSize',5,'MarkerEdgeColor','black','MarkerFaceColor','black','linewidth',1.5);
hold on;
plot(Power2,Temperature_fan_50,'bs','MarkerSize',5,'MarkerEdgeColor','blue','MarkerFaceColor','blue','linewidth',1.5);
hold on;
plot(y,Temperature_fan_100,'r^','MarkerSize',5,'MarkerEdgeColor','red','MarkerFaceColor','red','linewidth',1.5);
hold on;
plot(Power2, Temperature_fan_50_data_poly2_fit,'b--')
hold on;
plot(y, Temperature_fan_100_data_poly2_fit,'r--')
hold on;
plot(Power1, Temperature_No_fan_data_poly2_fit,'k--')
yline(100,'--',"Sat. point",'FontSize',14,'linewidth',1.5,'FontName','Arial')
yline(120,'--',"Op. limit",'FontSize',14,'linewidth',1.5,'FontName','Arial')
xlabel('Power load, \itP\rm_{load} (W)')
ylabel('Base plate temperature, \itT\rm_{bp} (^\circC)');

legend('No Fan', '50% Fan', '100% Fan','location','southeast');
ylim([40 130])
set(gca,'FontSize',16);
set(gca,'FontName','Arial')

p0 = [-0.0494 4.964 4.7287 - 120];
r0 = roots(p0);

nofan_limit = 36.4254;

p50 = [-0.0039 1.3933 33.986 - 120];
r50 = roots(p50);

fan50_limit = 79.3651;

p100 = [-0.0054 1.3952 31.497 - 120];
r100 = roots(p100);

fan100_limit = 111.8829;

power_load = [0 36.4 36.400001 79.4 79.400001 111.9];
fan_power = [0 0 50 50 100 100];


figure
plot(power_load, fan_power,'k','LineWidth',1.5)

xlabel('Power load, \itP\rm_{load} (W)')
ylabel('Fan power (%)');

ylim([0 110])
set(gca,'FontSize',20);
set(gca,'FontName','Arial')