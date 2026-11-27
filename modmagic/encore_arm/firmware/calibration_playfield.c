/* The diagnostic links the production playfield scope as a second renderer. */
#include <stdint.h>

enum { RING=1024 };
extern uint8_t ring[RING];
extern uint32_t active;

#include "calibration_playfield_assets.h"
#define ENCORE_SCOPE_ASSETS_H
#include "scope.h"

void cal_pf_init(void) { scope_initialize(); }
void cal_pf_frame(void) { scope_frame_boundary(); }
void cal_pf_build(unsigned line,unsigned start,unsigned fill) { scope_build(line,start,fill); }
unsigned cal_pf_read(unsigned row,unsigned reg) { return (uint8_t)shown_scope[row*3+reg]; }
