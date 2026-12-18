// Decodes the runtime populations of one conformation component into canonical
// checkpoint order. Included through each_component.inc, which defines the CONF_* names.
dfloat CONF_VAR = CHECKPOINT_FIELD_MOMENT(CONF_JOIN(CONF_MOMENT, _C_INDEX));
dfloat CONF_FLUX_X = CHECKPOINT_FIELD_MOMENT(CONF_JOIN(CONF_MOMENT, _CX_INDEX));
dfloat CONF_FLUX_Y = CHECKPOINT_FIELD_MOMENT(CONF_JOIN(CONF_MOMENT, _CY_INDEX));
dfloat CONF_FLUX_Z = CHECKPOINT_FIELD_MOMENT(CONF_JOIN(CONF_MOMENT, _CZ_INDEX));
#include CONF_JOIN3(COLREC_, CONF_NAME, _RECONSTRUCTION)
#include "fragments/checkpoint_scalar_shared_pull.inc"
{
    const ghostFacePtrs SCALAR_GHOST_INTERFACE = checkpointFacePtrs(allInterfaces.CONF_FIELD, allInterfaces.CONF_JOIN(CONF_FIELD, Aux));
    const ghostFacePtrs SCALAR_GHOST_INTERFACE_COPY = checkpointFacePtrs(allInterfacesCopy.CONF_FIELD, allInterfacesCopy.CONF_JOIN(CONF_FIELD, Aux));
    #include "fragments/scalarTransport/scalar_popLoad.inc"
}

for (int q = 0; q < GQ; ++q) output.CONF_FIELD[node * GQ + q] = gNode[q];
