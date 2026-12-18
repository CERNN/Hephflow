// Writes the canonical checkpoint populations of one conformation component back
// to the runtime faces. Included through each_component.inc, which defines the CONF_* names.
loadShiftedCanonicalScalar(input.CONF_FIELD, gNode, x, y, zLocal);
{
    const ghostFacePtrs SCALAR_GHOST_INTERFACE = checkpointFacePtrs(allInterfaces.CONF_FIELD, allInterfaces.CONF_JOIN(CONF_FIELD, Aux));
    #include "fragments/scalarTransport/scalar_popSave.inc"
}
