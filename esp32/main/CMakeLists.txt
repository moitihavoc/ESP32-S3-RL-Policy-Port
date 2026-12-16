# Same policy.c as x86 and RISC-V; weights.h and test_data.h come from ../c
idf_component_register(SRCS "main.c" "../../c/policy.c"
                       INCLUDE_DIRS "../../c")
