#include "stage.h"

/* NTSC HBIOS 1.06, ARM/Thumb file offsets:
 * 0x1570..161e stages large ROMs, 0x1854..1894 selects bus and clock,
 * 0x0200..0290 reads the serial flash, 0x19400..1942b uses its upper half.
 * These registers are described in NXP LPC2101/02/03 UM10161. */
#define REG32(a) (*(volatile unsigned *)(a))
#define POWER_CONTROL REG32(0xe01fc0c4u)
#define PINSEL0 REG32(0xe002c000u)
#define PINSEL1 REG32(0xe002c004u)
#define DIR REG32(0x3fffc000u)
#define MASK REG32(0x3fffc010u)
#define SET REG32(0x3fffc018u)
#define CLR REG32(0x3fffc01cu)
#define SPI_CONTROL REG32(0xe0020000u)
#define SPI_STATUS REG32(0xe0020004u)
#define SPI_DATA REG32(0xe0020008u)
#define SPI_CLOCK REG32(0xe002000cu)
#define APB_DIVIDER REG32(0xe01fc100u)

#define STORE_SELECT (1u << 7)
#define CARD_SELECT (1u << 29)
#define SELECTS (STORE_SELECT | CARD_SELECT)
#define STORE_START 0x80000u
#define STORE_CAPACITY 0x80000u

typedef struct {
    unsigned mapper_mask;
    unsigned quota;
    unsigned burst;
} Transfer;

#ifdef HSD_COOPERATIVE
extern void hsd_checkpoint(void);
static void checkpoint(Transfer *bus)
{
    /* The ARM mapper resumes its 6507 bus service while serial flash CS
     * remains asserted. Its normal mask excludes both serial devices. */
    MASK = bus->mapper_mask;
    hsd_checkpoint();
    bus->mapper_mask = MASK;
    MASK = bus->mapper_mask & ~SELECTS;
}
#endif

static int receive_slow(Transfer *bus, unsigned status)
{
    for (unsigned batches = 0; batches < 32; ++batches) {
        for (unsigned waits = 0; waits < 32; ++waits) {
            if (status & 0xf8u) {
                int value = (int)(SPI_DATA & 255u);
                return status & 0x78u ? -1 : value;
            }
            status = SPI_STATUS;
        }
#ifdef HSD_COOPERATIVE
        checkpoint(bus);
#else
        (void)bus;
#endif
    }
    (void)SPI_DATA;
    return -1;
}

/* SPIF with all error flags clear is the common buffered-read path. */
static inline int receive(Transfer *bus)
{
    unsigned status = SPI_STATUS;
    if (status == 0x80u)
        return (int)(SPI_DATA & 255u);
    return receive_slow(bus, status);
}

static inline void completed(Transfer *bus, unsigned bytes)
{
#ifdef HSD_COOPERATIVE
    bus->quota -= bytes;
    if (!bus->quota) {
        bus->quota = bus->burst;
        checkpoint(bus);
    }
#else
    (void)bus;
    (void)bytes;
#endif
}

static int command_byte(Transfer *bus, unsigned out)
{
    SPI_DATA = out;
    int value = receive(bus);
    if (value >= 0)
        completed(bus, 1);
    return value;
}

static int receive_payload(Transfer *bus, unsigned char *destination, unsigned length)
{
    /* Keep exactly one SPI transfer in flight. Start the next transfer
     * before storing the previous byte or yielding. The peripheral holds
     * the one completed result while the mapper services the console. */
    SPI_DATA = 255;
    unsigned before_last = length - 1;
    while (before_last) {
        unsigned count = before_last;
#ifdef HSD_COOPERATIVE
        if (count > bus->quota)
            count = bus->quota;
#endif
        unsigned char *end = destination + count;
        do {
            int previous = receive(bus);
            if (previous < 0)
                return 0;
            SPI_DATA = 255;
            *destination++ = (unsigned char)previous;
        } while (destination != end);
        before_last -= count;
        completed(bus, count);
    }
    int last = receive(bus);
    if (last < 0)
        return 0;
    *destination = (unsigned char)last;
    completed(bus, 1);
    return 1;
}

int stage_read(unsigned offset, unsigned char *destination, unsigned length)
{
    if (offset > STORE_CAPACITY || length > STORE_CAPACITY - offset)
        return 0;
    if (length == 0)
        return 1;
    if (!destination)
        return 0;

    unsigned power = POWER_CONTROL;
    POWER_CONTROL = power | (1u << 8);
    unsigned control = SPI_CONTROL;
    unsigned clock = SPI_CLOCK;
    unsigned mux0 = PINSEL0;
    unsigned mux1 = PINSEL1;
    unsigned direction = DIR;
    /* Divisor 10 is the fast clock in the shipped BIOS. If a different
     * boot path divided the APB clock, budget fewer SPI bytes per slice. */
    unsigned divider = APB_DIVIDER & 3u;
    unsigned burst = divider == 1 ? 4u : (divider == 2 ? 2u : 1u);
    Transfer bus = {MASK, burst, burst};
    MASK = bus.mapper_mask & ~SELECTS;
    unsigned old_selects = SET & SELECTS;

    /* Both chips must be deselected before selecting SPI on the shared pins.
     * Only P0.4/5/6 change function, P0.7 and P0.29 are active-low GPIO.
     * Keep all other cart signals, including the live 6507 data bus, intact. */
    DIR = direction | SELECTS;
    SET = SELECTS;
    PINSEL1 = mux1 & ~(3u << 26);
    PINSEL0 = (mux0 & ~0xff00u) | 0x1500u;
    SET = SELECTS;
    SPI_CLOCK = 10;
    SPI_CONTROL = 0x820u;
    (void)SPI_STATUS;
    (void)SPI_DATA;

    unsigned address = STORE_START + offset;
    CLR = STORE_SELECT;
    int ok = command_byte(&bus, 3u) >= 0 && command_byte(&bus, address >> 16) >= 0
          && command_byte(&bus, (address >> 8) & 255u) >= 0
          && command_byte(&bus, address & 255u) >= 0
          && receive_payload(&bus, destination, length);

    SET = SELECTS;
    SPI_CONTROL = control;
    SPI_CLOCK = clock;
    PINSEL0 = mux0;
    PINSEL1 = mux1;
    /* Return previously driven GPIO chip-select levels after restoring the
     * mux; pins the caller left as inputs go back to input mode first. */
    DIR = (DIR & ~SELECTS) | (direction & SELECTS);
    CLR = (~old_selects) & SELECTS & direction;
    MASK = bus.mapper_mask;
    POWER_CONTROL = power;
    return ok;
}

