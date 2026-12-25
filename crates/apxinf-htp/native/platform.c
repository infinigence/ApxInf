#include "platform.h"
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <HAP_compute_res.h>
#include <string.h>

#if !defined(__hexagon__) || __HEXAGON_ARCH__ != 79
#error This platform service is cDSP-only (v79).
#endif

#pragma weak HAP_power_set
#pragma weak HAP_power_destroy
#pragma weak HAP_set_dcvs_v3_protected_bus_corners
#pragma weak HAP_set_dcvs_v3_core_perf_mode
#pragma weak HAP_set_dcvs_v3_bus_perf_mode
#pragma weak HAP_set_ddr_perf_mode
#pragma weak HAP_compute_res_attr_init
#pragma weak HAP_compute_res_attr_set_vtcm_param
#pragma weak HAP_compute_res_attr_set_vtcm_param_v2
#pragma weak HAP_compute_res_attr_set_cache_mode
#pragma weak HAP_compute_res_acquire
#pragma weak HAP_compute_res_attr_get_vtcm_ptr_v2
#pragma weak HAP_compute_res_release

#define APX_VTCM_BYTES (8u * 1024u * 1024u)
#define APX_VTCM_TIMEOUT_US 100000u

static unsigned g_vtcm_ctx;
static void *g_vtcm_ptr;
static size_t g_vtcm_bytes;
static unsigned char g_power_ctx;
static int g_power_active;

static void power_up_compute_hal(void) {
    if (!HAP_power_set) return;
    HAP_power_request_t req;
    memset(&req, 0, sizeof req);
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (!HAP_power_set(&g_power_ctx, &req)) g_power_active = 1;
    memset(&req, 0, sizeof req);
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 1;
    if (!HAP_power_set(&g_power_ctx, &req)) g_power_active = 1;
    memset(&req, 0, sizeof req);
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = 1;
    int rc = HAP_power_set(&g_power_ctx, &req);
    if (rc != 0) {
        memset(&req, 0, sizeof req);
        req.type = HAP_power_set_HMX_v2;
        req.hmx_v2.set_power = 1;
        req.hmx_v2.power_up = 1;
        req.hmx_v2.pick_default = 1;
        rc = HAP_power_set(&g_power_ctx, &req);
    }
    if (!rc) g_power_active = 1;
}

static int power_begin(void) {
    power_up_compute_hal();
    if (!HAP_power_set || !HAP_set_dcvs_v3_protected_bus_corners ||
        !HAP_set_dcvs_v3_core_perf_mode || !HAP_set_dcvs_v3_bus_perf_mode ||
        !HAP_set_ddr_perf_mode)
        return -1;
    HAP_power_request_t req;
    memset(&req, 0, sizeof req);
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 10;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = HAP_DCVS_LPM_LEVEL1;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    (void)HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    (void)HAP_set_dcvs_v3_core_perf_mode(&req, HAP_DCVS_CLK_PERF_HIGH);
    (void)HAP_set_dcvs_v3_bus_perf_mode(&req, HAP_DCVS_CLK_PERF_HIGH);
    (void)HAP_set_ddr_perf_mode(&req, 1);
    const int rc = HAP_power_set(&g_power_ctx, &req);
    if (!rc) g_power_active = 1;
    return rc;
}

static void power_end(void) {
    if (g_power_active && HAP_power_destroy) {
        (void)HAP_power_destroy(&g_power_ctx);
        g_power_active = 0;
    }
}

int apx_platform_init(void) {
    if (g_vtcm_ctx) return 0;
    if (!HAP_compute_res_attr_init ||
        (!HAP_compute_res_attr_set_vtcm_param_v2 &&
         !HAP_compute_res_attr_set_vtcm_param) ||
        !HAP_compute_res_attr_set_cache_mode ||
        !HAP_compute_res_acquire ||
        !HAP_compute_res_attr_get_vtcm_ptr_v2 ||
        !HAP_compute_res_release)
        return -1;
    compute_res_attr_t attr;
    memset(&attr, 0, sizeof attr);
    int rc = HAP_compute_res_attr_init(&attr);
    // A single-page VTCM mapping lets HMX address the full 8 MiB region;
    // the multi-page v2 mapping written by the older API faults in HMX above
    // 4 MiB (precise exception 0x2601). Use the legacy b_single_page flag
    // when the runtime exports it and keep the v2 call as a fallback.
    if (!rc && HAP_compute_res_attr_set_vtcm_param)
        rc = HAP_compute_res_attr_set_vtcm_param(&attr, APX_VTCM_BYTES, 1);
    else if (!rc && HAP_compute_res_attr_set_vtcm_param_v2)
        rc = HAP_compute_res_attr_set_vtcm_param_v2(&attr, APX_VTCM_BYTES, 0, 0);
    // Ask for the HMX resource on this VTCM context; best-effort so older
    // stock HAP builds keep the HVX decode path working.
    if (!rc) (void)HAP_compute_res_attr_set_hmx_param(&attr, 1);
    if (!rc) rc = HAP_compute_res_attr_set_cache_mode(&attr, 0);
    if (rc) return rc;
    const unsigned ctx = HAP_compute_res_acquire(&attr, APX_VTCM_TIMEOUT_US);
    if (!ctx) return -2;
    void *ptr = NULL;
    unsigned int got = 0;
    rc = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &got);
    if (rc || !ptr || got < APX_VTCM_BYTES) {
        (void)HAP_compute_res_release(ctx);
        return rc ? rc : -3;
    }
    g_vtcm_ctx = ctx;
    g_vtcm_ptr = ptr;
    g_vtcm_bytes = got;
    // Power profile is best-effort: a missing HAP symbol or rejected burst
    // request must not make the graph unusable.
    (void)power_begin();
    return 0;
}

void apx_platform_shutdown(void) {
    power_end();
    if (g_vtcm_ctx) {
        (void)HAP_compute_res_release(g_vtcm_ctx);
        g_vtcm_ctx = 0;
        g_vtcm_ptr = NULL;
        g_vtcm_bytes = 0;
    }
}

void *apx_platform_vtcm(size_t *bytes) {
    if (bytes) *bytes = g_vtcm_bytes;
    return g_vtcm_ptr;
}

unsigned apx_platform_compute_ctx(void) {
    return g_vtcm_ctx;
}
