/*******************************************************
 * Offline RTKLIB preprocessing exporter for TC_GNSS_INS.
 *
 * This is a thin entry point around the GraphGNSSLib-modified RTKLIB chain.
 * The actual GNSS products are still generated inside RTKLIB/pntpos.cpp.
 * CSV export is enabled by setting ESMHE_RTKLIB_EXPORT_DIR.
 *******************************************************/

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ros/ros.h>

#if __has_include("../../RTKLIB/src/rtklib.h")
#include "../../RTKLIB/src/rtklib.h"
#else
#include "../../third_party/GraphGNSSLib_RTKLIB/src/rtklib.h"
#endif

extern void pntposRegisterPub(ros::NodeHandle &n);
extern void postposRegisterPub(ros::NodeHandle &n);
extern void rtkposRegisterPub(ros::NodeHandle &n);

extern int showmsg(char *format, ...)
{
    va_list arg;
    char buff[1024];
    if (*format) {
        va_start(arg, format);
        vsprintf(buff, format, arg);
        va_end(arg);
        printf("%s\n", buff);
    }
    return 0;
}

extern void settspan(gtime_t ts, gtime_t te) {}
extern void settime(gtime_t time) {}

static void usage()
{
    printf("usage: rtklib_preprocess_export <rover.obs> <base.obs> <beidou.nav> <gps.nav> <output.pos>\n");
    printf("\n");
    printf("Before running, set ESMHE_RTKLIB_EXPORT_DIR to the CSV output directory.\n");
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "rtklib_preprocess_export_node");
    ros::NodeHandle nh("~");

    if (argc < 6) {
        usage();
        return -1;
    }

    const char *export_dir = getenv("ESMHE_RTKLIB_EXPORT_DIR");
    if (!export_dir || export_dir[0] == '\0') {
        printf("error: ESMHE_RTKLIB_EXPORT_DIR is not set\n");
        return -2;
    }

    postposRegisterPub(nh);
    rtkposRegisterPub(nh);
    pntposRegisterPub(nh);

    prcopt_t prcopt = prcopt_default;
    solopt_t solopt = solopt_default;
    filopt_t filopt = {""};

    prcopt.mode = PMODE_KINEMA;
    prcopt.navsys = SYS_ALL;
    prcopt.nf = 2;
    prcopt.soltype = 2;
    prcopt.elmin = 15.0 * D2R;
    prcopt.tidecorr = 0;
    prcopt.posopt[4] = 0;
    prcopt.tropopt = TROPOPT_SAAS;
    prcopt.ionoopt = IONOOPT_BRDC;
    prcopt.sateph = EPHOPT_BRDC;
    prcopt.modear = 3;

    /* Base HKSC ECEF position used by the GraphGNSSLib example.  It only
     * affects relative/RTK branches; SPP pseudorange export is generated in
     * pntpos.cpp from rover observations. */
    prcopt.rb[0] = -2414266.9197;
    prcopt.rb[1] = 5386768.9868;
    prcopt.rb[2] = 2407460.0314;

    solopt.outopt = 1;
    solopt.timef = 0;
    solopt.timeu = 3;
    solopt.sep[0] = ',';
    solopt.sstat = 0;
    solopt.trace = 0;
    solopt.posf = SOLF_LLH;
    solopt.height = 0;

    char *infile[4];
    infile[0] = argv[1];
    infile[1] = argv[2];
    infile[2] = argv[3];
    infile[3] = argv[4];
    char *outfile = argv[5];

    gtime_t ts = {0}, te = {0};
    double ti = 0.0;
    double tu = 0.0;

    printf("[RTKLIB_EXPORT] export_dir=%s\n", export_dir);
    printf("[RTKLIB_EXPORT] rover=%s\n", infile[0]);
    printf("[RTKLIB_EXPORT] base=%s\n", infile[1]);
    printf("[RTKLIB_EXPORT] beidou_nav=%s\n", infile[2]);
    printf("[RTKLIB_EXPORT] gps_nav=%s\n", infile[3]);
    printf("[RTKLIB_EXPORT] output_pos=%s\n", outfile);

    int stat = postpos(ts, te, ti, tu, &prcopt, &solopt, &filopt, infile, 4, outfile, "", "");
    if (stat == 0) {
        printf("[RTKLIB_EXPORT] finished\n");
    } else {
        printf("[RTKLIB_EXPORT] finished with status=%d\n", stat);
    }
    return stat;
}
