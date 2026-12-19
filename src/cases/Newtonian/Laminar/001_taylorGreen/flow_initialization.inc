#ifdef TGV_2D
    // Uniform in z. This vortex is an exact solution of the Navier-Stokes equations.
    rho = RHO_0 + (1.0/(4.0*cs2))*RHO_0*U_MAX*U_MAX*(cos(2*(x) / L) + cos(2*(y) / L));
    ux =   U_MAX * sin((x) / L) * cos((y) / L);
    uy = - U_MAX * cos((x) / L) * sin((y) / L);
    uz = 0.0;
#else
    rho = RHO_0 + (1.0/(16.0*cs2))*RHO_0*U_MAX*U_MAX*(cos(2*(x) / L) + cos(2*(y) / L))*(cos(2*(z) / L) + 2.0);
    ux =   U_MAX * sin((x) / L) * cos((y) / L) * cos((z) / L);
    uy = - U_MAX * cos((x) / L) * sin((y) / L) * cos((z) / L);
    uz = 0.0;
#endif // TGV_2D

#ifdef TGV_CONSERVATION_TEST
    ux += TGV_MEAN_UX;
    uy += TGV_MEAN_UY;
    uz += TGV_MEAN_UZ;
#endif // TGV_CONSERVATION_TEST


#ifdef OMEGA_FIELD
omega = OMEGA;
#endif