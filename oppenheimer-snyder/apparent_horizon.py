import numpy as np
import matplotlib.pyplot as plt
 
#parametry hvězdy:
beta = 0.1
R = 2.1 #(R v jednotkách M)

k = 2/R - beta**2 #gaussovská křivost

m = 10 #počet geodetik, které se vykreslí

#plt.rcParams['text.usetex'] = True
plt.figure(figsize=(8, 8))

if beta < np.sqrt(2/R) or beta> np.sqrt(2/R):
	Ra = 2/k  #maximální vzdálenost hraniční částice v minulosti
else:
	Ra = 0		#je to jedno, irelevatní veličina pro tyto případy
if beta < np.sqrt(2/R):
	def tau(x,rm):
		return np.sqrt(Ra**3/2)*(np.arccos(np.sqrt(x/rm))+np.sqrt(x/rm)*np.sqrt(1-x/rm)-np.arccos(np.sqrt(R/Ra))-np.sqrt(R/Ra)*np.sqrt(1-R/Ra)) #teoreticka zavislost FLRW (K=1)
	x = np.linspace(0, R, 1000)
	for i in range(0,m+1,1):
		y = tau(x,i/m*Ra)
		plt.plot(x,y,"m")
	plt.fill_between(x,tau(x,Ra),alpha=0.15, color="m")
	
	plt.ylim(0, tau(0,Ra)*1.67)

	horizon = tau(2,Ra) 
	x1, y1 = [2, 2], [horizon, tau(0,Ra)*2]
	plt.plot(x1, y1, linestyle = '--', color = "k")


elif beta > np.sqrt(2/R):
	def tau(x,rp):
		return -np.sqrt(beta**2-2/R)**(-3)*(np.sqrt(((beta**2*R-2)*x/rp)**2 + 2*x/rp*(beta**2*R-2)) - np.arccosh((beta**2*R-2)*x/rp + 1) - np.sqrt((beta**2*R-2)**2 + 2*(beta**2*R-2)) + np.arccosh(beta**2*R - 1)) #teoreticka zavislost FLRW (K=-1)
	x = np.linspace(0, R, 1000)
	for i in range(0,m+1,1):
		y = tau(x,i/m*R)
		plt.plot(x,y,"m")
	plt.fill_between(x,tau(x,R),alpha=0.15, color="m")

	
	plt.ylim(0, tau(0,R)*1.67)

	horizon = tau(2,R)
	x1, y1 = [2, 2], [horizon, tau(0,Ra)*2]
	plt.plot(x1, y1, linestyle = '--', color = "k")

		
else:
	def tau(x,rp):
		return -2/3*rp/np.sqrt(2/rp)*(x/rp)**(3/2) + 2/3*rp/np.sqrt(2/rp) #teoreticka zavislost FLRW (K=0)
	x = np.linspace(0, R, 1000)
	for i in range(1,m+1,1):
		y = tau(x,i/m*R)
		plt.plot(x,y,"m")
	plt.fill_between(x,tau(x,R),alpha=0.15, color="m")

	
	plt.ylim(0, tau(0,R)*1.67)

	horizon = tau(2,R)
	x1, y1 = [2, 2], [horizon, tau(0,Ra)*2]
	plt.plot(x1, y1, linestyle = '--', color = "k")



plt.xlim(1.2, 2.1)
plt.yticks(fontsize="15")
plt.xticks(fontsize="15")
plt.grid(True, linestyle="-", linewidth=0.5, alpha=0.25)
plt.legend()
plt.xlabel(r"$\frac{r}{M}$",fontsize="30")
plt.ylabel(r"$\frac{\tau}{M}$",fontsize="30")

#počáteční podmínky geodetiky:

m = 20 #počet světelných geodetik
for i in range(m):
	rmin = i/m*R
	taumin = 0
	rmax = R #maximum v rhat souřadnici

	n = 200 #přesnost

	dr = (rmax-rmin)/n #krok v r-hat souřadnici

	rhat_values = np.linspace(rmin, rmax, n)

	tau = taumin
	geodesic_tau = []
	geodesic_r = []

	for rhat in rhat_values:

		if beta < np.sqrt(2/R):

			etamin = np.arccos(1-R*beta**2) #počáteční konformní čas
			eta = np.arcsin(np.sqrt(k)*rhat/R) - np.arcsin(np.sqrt(k)*rmin/R) + etamin #konformní čas
			A = 1/(R*k)*(1 + np.cos(eta))
			tau = 1/k**(3/2)*(eta + np.sin(eta) - etamin - np.sin(etamin))
			geodesic_tau.append(tau)
			geodesic_r.append(rhat*A)
		
		elif beta > np.sqrt(2/R):

			etamin = np.arccosh(R*beta**2-1) #počáteční konformní čas
			eta = -np.arcsinh(np.sqrt(-k)*rhat/R) + np.arcsinh(np.sqrt(-k)*rmin/R) + etamin #konformní čas
			A = 1/(R*k)*(1 - np.cosh(eta))
			tau = -1/(-k)**(3/2)*(-eta + np.sinh(eta) + etamin - np.sinh(etamin))
			geodesic_tau.append(tau)
			geodesic_r.append(rhat*A)
		

		else:
			A = (1-3/np.sqrt(2*R**3)*tau)**(2/3)

			geodesic_tau.append(tau)
			geodesic_r.append(rhat*A)

			dtau = A / np.sqrt(
				1+(beta**2-2/R)*rhat**2/R**2
			)

			tau += dtau * (rmax-rmin)/n
		

	plt.plot(geodesic_r,geodesic_tau,linewidth = 1.5, color="orange")

#apparent horizon:

horizon_tau = []   
horizon_r = []

if beta < np.sqrt(2/R):

    etamin = np.arccos(1-R*beta**2) #počáteční konformní čas
    eta_values = np.linspace(np.arccos(2*k-1), np.pi, n) #konformní čas
    for eta in eta_values:
        A = 1/(R*k)*(1 + np.cos(eta))
        tau = 1/k**(3/2)*(eta + np.sin(eta) - etamin - np.sin(etamin))
        rhat = np.sqrt((1 + np.cos(eta))/(2*k/R**2))   
        horizon_tau.append(tau)
        horizon_r.append(rhat*A)
        
elif beta > np.sqrt(2/R):

    etamin = np.arccosh(R*beta**2-1) #počáteční konformní čas
    eta_values = np.linspace(0, np.arccosh(1-2*k), n) #konformní čas
    for eta in eta_values:
        A = 1/(R*k)*(1 - np.cosh(eta))
        tau = -1/(-k)**(3/2)*(-eta + np.sinh(eta) + etamin - np.sinh(etamin))
        rhat = np.sqrt((1 - np.cosh(eta))/(2*k/R**2))
        horizon_tau.append(tau)
        horizon_r.append(rhat*A)
        
plt.plot(horizon_r,horizon_tau,linewidth = 1.5, color="red")

plt.text(
    1.95, 0.7,
    r"$H^3$",
    transform=plt.gca().get_xaxis_transform(),
    fontsize=20,
    ha="center",
    va="top"
)


plt.text(
    0.85, 0.95,
    rf"$\beta = {beta}$",
    transform=plt.gca().transAxes,
    fontsize=20,
    ha="right",
    va="top"
)

if beta < np.sqrt(2/R):
    eta_horizon = np.arccos(2*k-1)
    etamin = np.arccos(1-R*beta**2)
    tau_horizon = 1/k**(3/2)*(eta_horizon + np.sin(eta_horizon) - etamin - np.sin(etamin))
    tau_singularity = 1/k**(3/2)*(np.pi - etamin - np.sin(etamin))
elif beta > np.sqrt(2/R):
    eta_horizon = np.arccosh(1-2*k)
    etamin = np.arccosh(R*beta**2-1) #počáteční konformní čas
    tau_horizon = -1/(-k)**(3/2)*(-eta_horizon + np.sinh(eta_horizon) + etamin - np.sinh(etamin))
    tau_singularity = -1/(-k)**(3/2)*(etamin - np.sinh(etamin))
    
plt.ylim(0*tau_horizon, tau_singularity*0.8)


plt.savefig("apparent_horizon.pdf", format = "pdf")

	#grafy ---->

	
