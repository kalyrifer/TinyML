clc; clear; close all

t0_tc = 22.4325891999997765049;
t0_ir = 23.1;
t_diff = t0_ir - t0_tc;
power_load = 100;

ir_output = readmatrix('50W_Max_T_Test_1.csv');
t = ir_output(:,3);
temp = ir_output(:,4);

tc_output = readmatrix('50W_Test_1_water.lvm','FileType','text','NumHeaderLines',23);
t_tc = tc_output(:,1) + t_diff;
T_bolt = tc_output(:,2);
T_source = tc_output(:,3);
T_pcb = tc_output(:,4);
T_ambient = tc_output(:,5);

figure
plot(t,temp,'r-','LineWidth',1.5)
hold on
plot(t_tc,T_bolt,'-','Color',[1/255,68/255,33/255],'LineWidth',1.5)
hold on
plot(t_tc,T_source,'b-','LineWidth',1.5)
hold on
plot(t_tc,T_pcb,'-','Color',[127/255,0,1],'LineWidth',1.5)
hold on
plot(t_tc,T_ambient,'k-','LineWidth',1.5)
yline(100,'--',"Sat. point",'FontSize',14,'linewidth',1.5,'FontName','Arial')
xlabel('Time, \itt\rm (s)')
ylabel('Temperature, \itT\rm (^{\circ}C)')
legend('Base plate','Bolt','Source','PCB','Ambient','Location','best')
set(gca,'FontName','Arial')
set(gca,'FontSize',16)
xlim ([0 800])

