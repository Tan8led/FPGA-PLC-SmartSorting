set ready [open ready w]
close $ready
set idle 0
while {![file exists exit.flag]} {
    if {![file exists request]} {
        after 5
        incr idle
        if {$idle > 120000} {
            # The controller refreshes its lease even if a slot is unused.
            if {![file exists lease] || [clock seconds] - [file mtime lease] > 300} {break}
            set idle 0
        }
        continue
    }
    set idle 0
    run all
    file delete request
    file rename trace.tmp response
}
quit
