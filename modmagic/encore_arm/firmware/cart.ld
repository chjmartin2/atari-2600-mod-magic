OUTPUT_FORMAT(elf32-littlearm)
ENTRY(cart_entry)
MEMORY {
    TABLES (r) : ORIGIN = 0x800, LENGTH = 0x400
    ARM_GAP (rx) : ORIGIN = __kernel_end, LENGTH = 0x17f4 - __kernel_end
    PROGRAM (rx) : ORIGIN = 0x1800, LENGTH = 0x6800
    USER_RAM (rw) : ORIGIN = 0x40000810, LENGTH = 0x15f0
}
SECTIONS {
    .tables : { *(.encore_tables) *(.encore_tables.probe) } >TABLES
    .arm_gap : { /* ARM_GAP_SECTIONS */ } >ARM_GAP
    .text : { KEEP(*(.entry)) *(.text*) *(.rodata*) . = ALIGN(4); } >PROGRAM
    .bss (NOLOAD) : { . = ALIGN(8); bss_begin = .; *(.bss*) *(COMMON) . = ALIGN(4); bss_end = .; } >USER_RAM
    .data : { *(.data*) } >USER_RAM
    /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment*) *(.eh_frame*) }
}
ASSERT(SIZEOF(.data)==0, "Unexpected initialized writable data")
ASSERT(bss_end <= 0x40001E00, "CDFJ main stack reservation exceeded")

