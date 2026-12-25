import simulation.track

track = simulation.track.Track()
track.generate_track()

print(track.get_track())
print(track._outer_track)
print(track._inner_track)
