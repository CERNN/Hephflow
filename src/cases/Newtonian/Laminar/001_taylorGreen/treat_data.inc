// h_fMom is the complete decomposition-independent host snapshot assembled
// before report treatment.
totalKineticEnergy(h_fMom, step);
#ifdef TGV_CONSERVATION_TEST
    totalMassAndMomentum(h_fMom, step);
#endif // TGV_CONSERVATION_TEST
