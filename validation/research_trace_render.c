/* Cartridge audition and offline search. Same integer phases, filter and error-feedback DAC.
   In an x64 Visual Studio developer prompt, build the optional rate-aware renderer with
   cl /nologo /O2 /MT /LD validation\research_trace_render.c /Fo:work\research_trace_rates.obj
      /link /OUT:native\research_trace_rates.dll /IMPLIB:work\research_trace_rates.lib */
#include <stdint.h>
#include <math.h>

__declspec(dllexport) void research_map_rate(const int64_t *events, int records,
    const int32_t *meta, int frames, int per_frame, int bits, int32_t *points, int16_t *gains)
{
    int sid[4]={0}, gain[4]={0}, record=0;
    int64_t phase[4]={0}, step[4]={0};
    for(int f=0; f<frames; ++f) {
        while(record<records && events[record*7]==f) {
            const int64_t *e=events+record*7; int c=(int)e[1];
            sid[c]=(int)e[2]; gain[c]=(int)e[3]; step[c]=e[5];
            if(e[4]) phase[c]=(e[6] << bits) >> 16;
            ++record;
        }
        for(int i=0; i<per_frame; ++i) for(int c=0;c<4;++c) {
            const int32_t *s=meta+3*sid[c];
            int64_t end=(int64_t)s[1]<<bits, loop=(int64_t)s[2]<<bits;
            if(loop<end && phase[c]>=end) phase[c]=(phase[c]-loop)%(end-loop)+loop;
            int active=phase[c]<end;
            *points++=s[0]+(active?(int)(phase[c]>>bits):s[1]-1);
            *gains++=(int16_t)(active?gain[c]:0);
            phase[c]+=step[c];
        }
        for(int c=0;c<4;++c) {
            const int32_t *s=meta+3*sid[c];
            int64_t end=(int64_t)s[1]<<bits;
            if(s[1]==s[2] && phase[c]>end) phase[c]=end;
        }
    }
}

__declspec(dllexport) void research_map(const int64_t *events, int records,
    const int32_t *meta, int frames, int per_frame, int32_t *points, int16_t *gains)
{
    research_map_rate(events, records, meta, frames, per_frame, 16, points, gains);
}

__declspec(dllexport) double research_render(const int32_t *points,const int16_t *gains,
    const int16_t *samples,const uint8_t *filter_on,int count,int filter_end,
    int b0,int a1,int a2,const int32_t *reference,int16_t *output,int32_t *raw,
    int dither)
{
    int64_t first=0,second=0; int carry=512;
    double sum=0, square=0;
    for(int i=0;i<count;++i,points+=4,gains+=4) {
        int mixed=samples[points[0]]*gains[0]+samples[points[1]]*gains[1]
                 +samples[points[2]]*gains[2]+samples[points[3]]*gains[3];
        if(i<filter_end) {
            int64_t product=(int64_t)b0*mixed;
            int filtered=(int)((product+first)>>12);
            first=2*product-(int64_t)a1*filtered+second;
            second=product-(int64_t)a2*filtered;
            if(filter_on[i]) mixed=filtered;
        }
        if(raw) raw[i]=mixed;
        int value=mixed+(dither?carry:0),level=value>>10;
        if(dither) carry=value&1023;
        if(level < -8) level=-8; if(level>7) level=7;
        if(output) output[i]=(int16_t)level;
        if(reference) { double error=16*level-reference[i]; sum+=error; square+=error*error; }
    }
    return square-sum*sum/count;
}
