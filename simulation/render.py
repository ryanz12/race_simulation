import pygame
import math
import settings

def draw_car(screen, car):
    surface = pygame.Surface((settings.CAR_LENGTH, settings.CAR_WIDTH), pygame.SRCALPHA)
    surface.fill(settings.CAR_COLOR)

    rotated = pygame.transform.rotate(
        surface, -math.degrees(car.angle)
    )

    rect = rotated.get_rect(center=(car.x, car.y))
    screen.blit(rotated, rect)
