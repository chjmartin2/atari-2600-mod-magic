#ifndef ENCORE_STAGE_H
#define ENCORE_STAGE_H

/* Read the stock Encore BIOS 1.06 serial game area. Returns one on a complete
 * transfer and zero on an error. The caller validates its own data signature.
 * Enter only while the 6507 is parked for the CDFJ+ ARM callback. */
int stage_read(unsigned offset, unsigned char *destination, unsigned length);

#endif
