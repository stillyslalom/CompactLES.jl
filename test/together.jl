# A collective call that is meant to fail must fail on every rank: a rank that
# throws while another waits in the next collective leaves the job hanging, and
# a test of it must end and say so. Included by mpi_tests.jl and hdf5_tests.jl.

"""
    outcome_together(f, name, comm; limit=120.0) -> String

Run the collective call `f()` and return the message of the exception it threw
on this rank, or `""`, once `f` has ended on every rank of `comm`. When some
rank is still inside `f` after `limit` seconds, a rank that has left it prints
`name` with its own outcome and aborts the job.
"""
function outcome_together(f, name, comm; limit=120.0)
    # The barrier runs on its own communicator, so that it cannot be matched
    # with the collective a waiting rank is blocked in.
    guard = MPI.Comm_dup(comm)
    message = try
        f()
        ""
    catch e
        sprint(showerror, e)
    end
    ended = MPI.Ibarrier(guard)
    deadline = time() + limit
    while !MPI.Test(ended)
        if time() > deadline
            println("rank $(MPI.Comm_rank(comm)): HANG in \"$name\": another rank did ",
                    "not return within $limit s of this one, which ",
                    isempty(message) ? "completed" : "threw: " * message)
            flush(stdout)
            MPI.Abort(comm, 1)
        end
        sleep(0.005)
    end
    MPI.free(guard)
    return message
end
