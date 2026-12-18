// Includes CONF_FRAGMENT once for every enabled conformation component.
// The including file defines CONF_FRAGMENT. The fragment can use:
//   CONF_FIELD     field name in structs, e.g. Axx
//   CONF_NAME      name used by the case and collision paths, e.g. AXX
//   CONF_MOMENT    prefix of the moment indices, e.g. A_XX
//   CONF_SOURCE    evolution source term, e.g. Gxx
//   CONF_VAR, CONF_FLUX_X/Y/Z    local variables, e.g. AxxVar, Axx_qx_t30
// Case files and the collision fragments see the expanded names.
#define CONF_JOIN_IMPL(a, b) a##b
#define CONF_JOIN(a, b) CONF_JOIN_IMPL(a, b)
#define CONF_JOIN3_IMPL(a, b, c) a##b##c
#define CONF_JOIN3(a, b, c) CONF_JOIN3_IMPL(a, b, c)
#define CONF_VAR CONF_JOIN(CONF_FIELD, Var)
#define CONF_FLUX_X CONF_JOIN(CONF_FIELD, _qx_t30)
#define CONF_FLUX_Y CONF_JOIN(CONF_FIELD, _qy_t30)
#define CONF_FLUX_Z CONF_JOIN(CONF_FIELD, _qz_t30)
#define SCALAR_GHOST_INTERFACE CONF_JOIN(ghostInterface, CONF_FIELD)
#define SCALAR_GHOST_INTERFACE_COPY CONF_JOIN3(ghostInterface, CONF_FIELD, Copy)

#ifdef A_XX_DIST
    #define CONF_FIELD Axx
    #define CONF_NAME AXX
    #define CONF_MOMENT A_XX
    #define CONF_SOURCE Gxx
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_XX_DIST
#ifdef A_XY_DIST
    #define CONF_FIELD Axy
    #define CONF_NAME AXY
    #define CONF_MOMENT A_XY
    #define CONF_SOURCE Gxy
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_XY_DIST
#ifdef A_XZ_DIST
    #define CONF_FIELD Axz
    #define CONF_NAME AXZ
    #define CONF_MOMENT A_XZ
    #define CONF_SOURCE Gxz
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_XZ_DIST
#ifdef A_YY_DIST
    #define CONF_FIELD Ayy
    #define CONF_NAME AYY
    #define CONF_MOMENT A_YY
    #define CONF_SOURCE Gyy
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_YY_DIST
#ifdef A_YZ_DIST
    #define CONF_FIELD Ayz
    #define CONF_NAME AYZ
    #define CONF_MOMENT A_YZ
    #define CONF_SOURCE Gyz
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_YZ_DIST
#ifdef A_ZZ_DIST
    #define CONF_FIELD Azz
    #define CONF_NAME AZZ
    #define CONF_MOMENT A_ZZ
    #define CONF_SOURCE Gzz
    #include CONF_FRAGMENT
    #undef CONF_FIELD
    #undef CONF_NAME
    #undef CONF_MOMENT
    #undef CONF_SOURCE
#endif // A_ZZ_DIST

#undef CONF_JOIN_IMPL
#undef CONF_JOIN
#undef CONF_JOIN3_IMPL
#undef CONF_JOIN3
#undef CONF_VAR
#undef CONF_FLUX_X
#undef CONF_FLUX_Y
#undef CONF_FLUX_Z
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
