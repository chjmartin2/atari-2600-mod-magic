OUTPUT_FORMAT(elf32-littlearm)
ENTRY(original_entry)
MEMORY {
    TABLES (r) : ORIGIN = 0x800, LENGTH = 0x400
    RASTER_INIT (rx) : ORIGIN = __kernel_padding, LENGTH = 0xd00 - __kernel_padding
    RUNTIME (rx) : ORIGIN = __kernel_end, LENGTH = 0x17f4 - __kernel_end
    BOOT (rx) : ORIGIN = 0x1800, LENGTH = 8
    USER_RAM (rw) : ORIGIN = 0x40000810, LENGTH = 0xaf0
}
SECTIONS {
    .tables : { *(.encore_tables) } >TABLES
    .raster_init : { *(.raster_init) *(.raster_init_data) } >RASTER_INIT
    .runtime : { *(.entry) *(.text*) *(.rodata*) . = ALIGN(4); } >RUNTIME
    .boot : { KEEP(*(.boot)) } >BOOT
    .bss (NOLOAD) : { . = ALIGN(8); bss_begin = .; *(.bss*) *(COMMON) . = ALIGN(4); bss_end = .; } >USER_RAM
    .data : { *(.data*) } >USER_RAM
    /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment*) *(.eh_frame*) }
}
ASSERT(SIZEOF(.data)==0, "Unexpected initialized writable data")
ASSERT(bss_end <= 0x40001300, "Scope overlaps the four-voice tracker state")
