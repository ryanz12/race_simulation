import pygame
import settings
import simulation.track

track = simulation.track.Track()
track.generate_track()

def main():
    pygame.init()
    screen = pygame.display.set_mode(
        (settings.WIDTH, settings.HEIGHT)
    )
    pygame.display.set_caption(settings.TITLE)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill(settings.BACKGROUND_COLOR)

        pygame.draw.polygon(screen, settings.TRACK_COLOR, track._outer_track)
        pygame.draw.polygon(screen, settings.BACKGROUND_COLOR, track._inner_track)
        pygame.display.flip()
        clock.tick(settings.FPS)

    pygame.quit()

if __name__ == '__main__':
    main()
